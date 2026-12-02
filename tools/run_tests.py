"""Compile and run Moxie's native Mojo tests, selectively and in parallel.

    pixi run test                         # every target
    pixi run test linear_model pipeline   # selected targets
    pixi run test --list                  # show targets and test counts
    pixi run test-fail [targets]          # compile-fail (negative) cases
    pixi run test --affected              # only tests reached by uncommitted changes
    pixi run test --affected --base main  # ... by changes since `main`
    pixi run test --affected --dry-run    # list them without compiling

`--affected` follows each test's imports (see tools/affected.py) and keeps the
tests whose import closure contains a changed file. Combine it with targets
to narrow further. Toolchain, root-manifest and assembler changes select all.

A target is a family/module name: anything with a directory under `tests/`,
`families/` or `shared/`, plus `core` for the top-level `tests/*.mojo`.

Tests compile from source against one assembled namespace (`builds/deps`).
Binaries are cached under `builds/bin/` and are rebuilt only when the
namespace, the test file, the sibling files in its directory or the compiler
flags change. Compiles run in parallel within a memory budget.

A test program is a `.mojo` file under a `tests/` folder with `def main(` that
does not read argv. Files under `consumers/`, `benchmarks/` or `references/`,
benchmark programs, and parity drivers (non-`test_` names containing parity,
driver, runner, oracle, reference, fixture or probe) are skipped. Negative files (under `negative/` or `compile_fail/`)
must fail to compile. Put `# expect-error: <text>` at the top of a negative
file to require that diagnostic.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import affected

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / 'builds/deps'
BIN = ROOT / 'builds/bin'
LOGS = ROOT / 'builds/logs'
FLAGS = ['-O3', '--fp-mode=contract=off']
SKIP_PARTS = {'consumers', 'benchmarks', 'references', 'builds', 'private', 'provenance'}
NEGATIVE_PARTS = {'negative', 'compile_fail'}
DRIVER_WORDS = ('parity', 'driver', 'runner', 'oracle', 'reference', 'fixture', 'probe')
# Shared support folders the legacy root build put on every root test's path.
# Retire entries as tests move to package-relative support imports.
ROOT_INCLUDES = ('tests/multioutput', 'tests/multiclass', 'tests/discriminant_analysis',
                 'tests/kernel_approximation',
                 'tests/frozen', 'examples/frozen', 'tests/pipeline', 'examples',
                 'examples/calibration_support', 'tests/compose/support')
# Cross-folder support imports not covered by the rules in includes().
EXTRA_INCLUDES = {
    'tests/metrics/': ('families/model_selection/algorithms/validation/tests',),
    'families/decomposition/tests/numax_pca/': ('families/decomposition/tests/pca',),
}
# Mojo programs whose checks run from a Python script (needs an extra env).
PYTHON_DRIVEN = {'tests/calibration/matplotlib/test_matplotlib.mojo'}
COMPILE_MB = 1500         # observed peak ~800 MB per -O3 test compile
COMPILE_TIMEOUT = 1800
RUN_TIMEOUT = 600
ENV = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           PYTHONDONTWRITEBYTECODE='1')


@dataclass(frozen=True)
class Test:
    target: str
    source: Path
    negative: bool

    @property
    def rel(self) -> Path:
        return self.source.relative_to(ROOT)

    @property
    def binary(self) -> Path:
        return BIN / self.rel.with_suffix('')

    @property
    def owner(self) -> Path:
        """Directory the program runs from: its family root, else the repo."""
        parts = self.rel.parts
        if parts[0] in ('families', 'shared') and len(parts) > 2:
            return ROOT / parts[0] / parts[1]
        return ROOT


# --------------------------------------------------------------- discovery

def target_roots() -> dict[str, list[Path]]:
    roots: dict[str, list[Path]] = {'core': []}
    for base in ('tests', 'families', 'shared'):
        for folder in sorted((ROOT / base).iterdir()):
            if folder.is_dir() and not folder.name.startswith(('.', '__')) and folder.name != 'compile_fail':
                if base == 'shared' and folder.name == 'assembly':
                    continue
                roots.setdefault(folder.name, []).append(folder)
    return roots


def _is_test_file(path: Path) -> bool:
    if path.suffix != '.mojo' or SKIP_PARTS & set(path.parts):
        return False
    return 'benchmark' not in path.stem


def _classify(path: Path, target: str) -> Test | None:
    rel_parts = set(path.relative_to(ROOT).parts)
    negative = (bool(NEGATIVE_PARTS & rel_parts) or path.stem.startswith(('negative', 'compile_'))
                or 'negative' in path.stem)
    text = path.read_text(errors='replace')
    if negative:
        return Test(target, path, True)
    if not re.search(r'^def main\(', text, re.M) or 'argv()' in text:
        return None
    if 'tests' not in rel_parts:          # family examples are not tests
        return None
    if not path.stem.startswith('test_') and any(w in path.stem for w in DRIVER_WORDS):
        return None                       # parity drivers run from their Python scripts
    if str(path.relative_to(ROOT)) in PYTHON_DRIVEN:
        return None
    return Test(target, path, False)


def discover(targets: list[str]) -> list[Test]:
    roots = target_roots()
    unknown = [t for t in targets if t not in roots]
    if unknown:
        raise SystemExit(f'unknown target(s): {", ".join(unknown)}; see --list')
    found: dict[Path, Test] = {}
    for target in targets or sorted(roots):
        if target == 'core':
            candidates = [*(ROOT / 'tests').glob('*.mojo'), *(ROOT / 'tests/compile_fail').glob('*.mojo')]
        else:
            candidates = [p for root in roots[target] for p in root.rglob('*.mojo')]
        for path in sorted(candidates):
            if path in found or not _is_test_file(path):
                continue
            test = _classify(path, target)
            if test:
                found[path] = test
    return list(found.values())


# ------------------------------------------------------------------- build

def run(cmd, **kwargs):
    return subprocess.run([str(c) for c in cmd], cwd=kwargs.pop('cwd', ROOT), env=ENV, **kwargs)


def assemble() -> str:
    """Assemble the root namespace once and return its content hash."""
    result = run([sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
                  '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS],
                 capture_output=True, text=True)
    if result.returncode:
        sys.exit(f'assembly failed:\n{result.stdout}{result.stderr}')
    return hashlib.sha256((DEPS / 'ASSEMBLY.json').read_bytes()).hexdigest()


def includes(test: Test) -> list[str]:
    paths = [DEPS]
    folder = test.source.parent
    while folder != ROOT and folder != folder.parent:        # support/ packages up the tree
        paths.append(folder)
        if folder.name == 'tests':
            break
        folder = folder.parent
    if test.owner != ROOT:
        paths += [test.owner / 'examples', test.owner / 'tests', test.owner / 'tests/support',
                  *sorted((test.owner / 'backends').glob('*'))]
    else:
        paths += [ROOT / p for p in ROOT_INCLUDES]
        paths.append(ROOT / 'examples' / test.rel.parts[1])
    rel = str(test.rel)
    for prefix, extra in EXTRA_INCLUDES.items():
        if rel.startswith(prefix):
            paths += [ROOT / p for p in extra]
    out = []
    for p in dict.fromkeys(paths):
        if p.exists():
            out += ['-I', str(p)]
    return out


def cache_key(test: Test, namespace: str, compiler: str) -> str:
    digest = hashlib.sha256()
    for part in (namespace, compiler, ' '.join(FLAGS), ' '.join(includes(test))):
        digest.update(part.encode())
    for sibling in sorted(test.source.parent.glob('*.mojo')):
        digest.update(sibling.name.encode())
        digest.update(sibling.read_bytes())
    for support in ('support', 'fixtures'):
        for path in sorted((test.source.parent / support).rglob('*.mojo')):
            digest.update(path.read_bytes())
    return digest.hexdigest()


def expected_error(test: Test) -> str | None:
    for line in test.source.read_text(errors='replace').splitlines()[:15]:
        m = re.match(r'#\s*expect-error:\s*(.+)', line.strip())
        if m:
            return m.group(1).strip()
    return None


@dataclass
class Result:
    test: Test
    stage: str          # compile | run | negative
    ok: bool
    seconds: float
    detail: str = ''
    cached: bool = False


def compile_one(test: Test, namespace: str, compiler: str) -> Result:
    start = time.time()
    log = LOGS / test.rel.with_suffix('.compile.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    test.binary.parent.mkdir(parents=True, exist_ok=True)
    stamp = test.binary.with_suffix('.key')
    key = cache_key(test, namespace, compiler)
    if not test.negative and test.binary.exists() and stamp.exists() and stamp.read_text() == key:
        return Result(test, 'compile', True, 0.0, cached=True)
    output = test.binary.with_name(test.binary.name + '.invalid') if test.negative else test.binary
    try:
        proc = run(['mojo', 'build', *FLAGS, *includes(test), test.source, '-o', output],
                   capture_output=True, text=True, timeout=COMPILE_TIMEOUT)
        text, code = proc.stdout + proc.stderr, proc.returncode
    except subprocess.TimeoutExpired:
        text, code = f'compile timed out after {COMPILE_TIMEOUT}s', -1
    log.write_text(text)
    elapsed = time.time() - start
    if test.negative:
        want = expected_error(test)
        if code == 0:
            return Result(test, 'negative', False, elapsed, 'compiled but must fail')
        if want and want not in text:
            return Result(test, 'negative', False, elapsed, f'missing diagnostic: {want!r}')
        return Result(test, 'negative', True, elapsed, '' if want else 'no expect-error marker')
    if code:
        stamp.unlink(missing_ok=True)
        first = next((l for l in text.splitlines() if 'error:' in l), text.strip()[-300:])
        return Result(test, 'compile', False, elapsed, first)
    stamp.write_text(key)
    return Result(test, 'compile', True, elapsed)


def run_one(test: Test) -> Result:
    start = time.time()
    log = LOGS / test.rel.with_suffix('.run.log')
    try:
        proc = run([test.binary], cwd=test.owner, capture_output=True, text=True, timeout=RUN_TIMEOUT)
        text, code = proc.stdout + proc.stderr, proc.returncode
    except subprocess.TimeoutExpired:
        text, code = f'run timed out after {RUN_TIMEOUT}s', -1
    log.write_text(text)
    detail = '' if code == 0 else (text.strip().splitlines() or [f'exit {code}'])[-1][:300]
    return Result(test, 'run', code == 0, time.time() - start, detail)


def select_affected(tests: list[Test], changed: list[str]) -> list[Test]:
    """Keep the tests whose import closure reaches a changed Mojo file."""
    if affected.is_global(changed):
        print(f'affected: {len(changed)} changed files include a toolchain/manifest/assembler change; selecting all')
        return tests
    nodes, deleted = affected.changed_nodes(changed)
    graph = affected.Graph()
    graph.prime()
    kept = [t for t in tests if graph.hit(t.source, includes(t), nodes, deleted)]
    print(f'affected: {len(changed)} changed files ({sum(1 for c in changed if c.endswith(".mojo"))} Mojo) '
          f'reach {len(kept)} of {len(tests)} {"negative cases" if tests and tests[0].negative else "tests"}')
    return kept


def default_jobs() -> int:
    try:
        avail = int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable')).split()[1]) // 1024
    except (OSError, StopIteration):
        avail = 8000
    # mojo build uses ~1.5-6 threads; half the cores avoids oversubscription.
    return max(1, min((os.cpu_count() or 2) // 2, avail // COMPILE_MB))


# -------------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('targets', nargs='*', help='family/module names (default: all)')
    parser.add_argument('--negative', action='store_true', help='run compile-fail cases instead')
    parser.add_argument('--list', action='store_true', help='list targets and test counts')
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('-k', dest='pattern', help='only tests whose path contains this text')
    parser.add_argument('-j', '--jobs', type=int, default=default_jobs())
    parser.add_argument('--affected', action='store_true',
                        help='only tests whose imports reach a changed file')
    parser.add_argument('--base', default='HEAD', help='git revision for --affected (default: HEAD)')
    parser.add_argument('--files', nargs='+', help='treat these repo-relative paths as changed')
    parser.add_argument('--dry-run', action='store_true', help='print the selected tests and stop')
    args = parser.parse_args()

    tests = discover(args.targets)
    if args.list:
        counts: dict[str, list[int]] = {}
        for t in tests:
            counts.setdefault(t.target, [0, 0])[t.negative] += 1
        for name, (pos, neg) in sorted(counts.items()):
            print(f'{name:28} {pos:4} tests {neg:4} negative')
        return 0
    tests = [t for t in tests if t.negative == args.negative]
    if args.pattern:
        tests = [t for t in tests if args.pattern in str(t.rel)]
    namespace = assemble() if tests and (args.affected or not args.dry_run) else ''
    if args.affected and tests:
        tests = select_affected(tests, args.files or affected.changed_files(args.base))
    if args.dry_run:
        for t in tests:
            print(t.rel)
        print(f'{len(tests)} {"negative cases" if args.negative else "tests"} selected')
        return 0
    if not tests:
        print('no tests selected')
        return 0

    compiler = run(['mojo', '--version'], capture_output=True, text=True).stdout.strip()
    print(f'{len(tests)} {"negative cases" if args.negative else "tests"}, {args.jobs} parallel compiles; {compiler}')
    results: list[Result] = []
    started = time.time()
    with futures.ThreadPoolExecutor(args.jobs) as compile_pool, \
         futures.ThreadPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as run_pool:
        pending = {compile_pool.submit(compile_one, t, namespace, compiler) for t in tests}
        while pending:
            done, pending = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
            for fut in done:
                res = fut.result()
                if res.stage == 'compile' and res.ok and not args.compile_only:
                    pending.add(run_pool.submit(run_one, res.test))
                if not res.ok or res.stage in ('run', 'negative') or args.compile_only:
                    results.append(res)
                    mark = 'PASS' if res.ok else 'FAIL'
                    extra = f' [{res.detail}]' if res.detail else ''
                    print(f'{mark} {res.stage:8} {res.seconds:6.1f}s {res.test.rel}{extra}', flush=True)
    failed = [r for r in results if not r.ok]
    print(f'\n{len(results) - len(failed)} passed, {len(failed)} failed in {time.time() - started:.0f}s'
          f' (logs: {LOGS.relative_to(ROOT)})')
    for r in failed:
        print(f'  FAIL {r.stage}: {r.test.rel}: {r.detail}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
