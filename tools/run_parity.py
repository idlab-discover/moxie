"""Run scikit-learn parity suites: all, selected, or only those a change reaches.

    pixi run parity-suites --list                    # suites, roots, oracle needs
    pixi run parity-suites svm mixture               # selected suites
    pixi run parity-suites --affected                # suites reached by uncommitted changes
    pixi run parity-suites --affected --base main    # ... by changes since `main`
    pixi run parity-suites --affected --dry-run      # list them without running

Each suite owns one or more root paths. A suite is affected when any non-doc
file under its roots changed (parity scripts, fixtures, oracle JSON, Mojo), or
when a Mojo program under its roots, or one its parity scripts generate,
imports a changed file (see tools/affected.py). Toolchain, manifest and assembler changes
select every suite.

Family suites call the family's own runner (`<script> parity`), which builds
its drivers and then compares with scikit-learn. Root suites (`tests/<name>`)
first compile the programs their `tools/<name>_checks.py` lists into the
legacy `builds/<path>` locations, in parallel and cached, then run that
module's `parity(run)`. Output goes to `builds/logs/parity/<suite>.log`.
Suites never run the native tests; use `pixi run test` for those.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import importlib
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import affected
import run_tests

ROOT = run_tests.ROOT
LOGS = ROOT / 'builds/logs/parity'
ENV = run_tests.ENV
PY = sys.executable


@dataclass(frozen=True)
class Suite:
    name: str
    roots: tuple[str, ...]
    command: tuple[str, ...] = ()        # family runner, run from the repo root
    checks: str = ''                     # tools/<checks>.py with sources() and parity(run)
    extra_sources: tuple[str, ...] = ()  # more programs to build for a root suite
    scripts: tuple[str, ...] = ()        # extra parity scripts run after `checks.parity`
    requires: tuple[str, ...] = ()       # oracle environments that must exist
    prepare: str = ''                    # how to create a missing oracle environment


def family(name: str, root: str, script: str, action: str | None = 'parity', **kw) -> Suite:
    command = (PY, script) + ((action,) if action else ())
    return Suite(name, (root,) + tuple(kw.pop('also', ())), command=command, **kw)


def root_suite(name: str, **kw) -> Suite:
    return Suite(name, (f'tests/{name}', f'tools/{name}_checks.py') + tuple(kw.pop('also', ())),
                 checks=f'{name}_checks', **kw)


COMPOSE_SCRIPTS = tuple(f'tests/compose/{p}' for p in (
    'columns/parity.py', 'columns/named_parity.py', 'columns/mixed_parity.py',
    'columns/mixed_encoders_parity.py', 'columns/mixed_text_parity.py',
    'columns/column_group_routing_parity.py', 'columns/column_group_projection_pipeline_parity.py',
    'columns/column_group_transformer_fit_parity.py', 'target/parity.py', 'target/ridge_search_parity.py',
    'models/parity.py', 'models/real_parity.py', 'pipeline/parity.py',
    'pipeline/mixed_ridge_parity.py', 'pipeline/mixed_ridge_search_parity.py'))

SUITES = {s.name: s for s in [
    # Families with their own runner.
    family('cluster', 'families/cluster', 'families/cluster/tools/check.py'),
    family('covariance', 'families/covariance', 'families/covariance/tools/check.py'),
    family('decomposition', 'families/decomposition', 'families/decomposition/tools/family.py'),
    family('decomposition-numax-pca', 'families/decomposition/backends/numax',
           'families/decomposition/tools/check_numax_pca.py',
           also=('families/decomposition/tests/numax_pca', 'families/decomposition/examples/numax_pca.mojo',
                 'families/decomposition/tools/check_numax_pca.py')),
    family('decomposition-numax-ipca', 'families/decomposition/backends/numax',
           'families/decomposition/tools/check_incremental_pca.py',
           also=('families/decomposition/tests/numax_incremental_pca', 'families/decomposition/tests/incremental_pca',
                 'families/decomposition/tools/check_incremental_pca.py')),
    family('ensemble', 'families/ensemble', 'families/ensemble/tools/check.py',
           requires=('families/ensemble/builds/oracle-env',), prepare='pixi run ensemble-prepare-oracle'),
    family('feature_extraction', 'families/feature_extraction', 'families/feature_extraction/tools/integration.py'),
    family('impute', 'families/impute', 'families/impute/tools/check.py', also=('tools/impute_checks.py',)),
    family('kernel_ridge', 'families/kernel_ridge', 'families/kernel_ridge/tools/check.py'),
    family('linear_model', 'families/linear_model', 'families/linear_model/tools/check.py',
           also=('tools/linear_model_checks.py',)),
    family('manifold', 'families/manifold', 'families/manifold/tools/parity.py', action=None),
    family('model_selection', 'families/model_selection', 'tools/model_selection_checks.py',
           also=('tools/model_selection_checks.py',)),
    family('neighbors', 'families/neighbors', 'families/neighbors/tools/check.py', also=('tools/neighbors_checks.py',),
           requires=('builds/neighbors/oracle-env',), prepare='pixi run python tools/prepare_neighbors_oracle.py'),
    family('neural_network', 'families/neural_network', 'families/neural_network/tools/integration.py'),
    family('preprocessing', 'families/preprocessing', 'families/preprocessing/tools/check.py'),
    family('semi_supervised', 'families/semi_supervised', 'families/semi_supervised/tools/parity.py', action=None),
    family('svm', 'families/svm', 'families/svm/tools/check.py'),
    family('feature_selection', 'tests/feature_selection', 'tools/feature_selection_checks.py',
           also=('tools/feature_selection_checks.py', 'tools/feature_selection_assembly.py'),
           requires=('builds/tree/oracle-env', 'families/ensemble/builds/oracle-env'),
           prepare='pixi run tree-prepare-oracle; pixi run ensemble-prepare-oracle'),
    family('tree', 'tests/tree', 'tools/tree_checks.py', also=('tools/tree_checks.py',),
           requires=('builds/tree/oracle-env',), prepare='pixi run tree-prepare-oracle'),
    family('serialization', 'tests/serialization_wire.py', 'tools/serialization_checks.py', action=None,
           also=('tests/test_serialization.mojo', 'tests/test_serialization_snappy.mojo',
                 'tools/serialization_checks.py')),
    # Core helpers under src/moxie/utils: build every program in the test folder, then compare.
    *(Suite(name, (f'tests/utils/{folder}',), extra_sources=(f'tests/utils/{folder}',),
            scripts=(f'tests/utils/{folder}/parity.py',))
      for name, folder in (('random', 'random'), ('labels', 'multiclass'))),
    Suite('numerics', ('tests/utils/numerics',), extra_sources=('tests/utils/numerics',),
          scripts=('tests/utils/numerics/parity.py', 'tests/utils/numerics/negative_contracts.py')),
    Suite('linalg', ('tests/_linalg',), extra_sources=('tests/_linalg',),
          scripts=tuple(f'tests/_linalg/{s}.py' for s in (
              'covariance_parity', 'reference_parity', 'parity', 'spectral_parity',
              'least_squares_parity', 'symmetric_parity', 'indefinite_parity',
              'slogdet_parity', 'fft_parity')),
          requires=('references/mojo-linalg/reference-lapack',),
          prepare='see docs/utils/linalg-validation.md, "Reference oracle"'),
    Suite('optimize', ('tests/_optimize',), extra_sources=('tests/_optimize',),
          scripts=tuple(f'tests/_optimize/{s}.py' for s in (
              'fixture_modules', 'lbfgs_parity', 'lbfgsb_parity', 'nnls_parity')),
          requires=('references/mojo-optimize/nnls-reference',),
          prepare='pixi run python tests/_optimize/reference/build.py <scipy checkout>; see docs/utils/optimize-validation.md'),
    Suite('special', ('tests/_special',), extra_sources=('tests/_special',),
          scripts=tuple(f'tests/_special/{s}' for s in ('parity.py', 'incomplete_gamma_parity.py', 'bessel_parity.py'))),
    # Root suites: compile tools/<name>_checks.sources(), then <name>_checks.parity(run).
    *(root_suite(name) for name in (
        'mixture', 'cross_decomposition', 'gaussian_process', 'multioutput', 'multiclass',
        'random_projection', 'isotonic', 'calibration', 'discriminant_analysis',
        'kernel_approximation', 'frozen')),
    root_suite('naive_bayes', requires=('builds/naive-bayes-reference-env',),
               prepare='see docs/naive_bayes/README.md'),
    root_suite('pipeline', extra_sources=('tests/compose',)),
    Suite('compose', ('tests/compose', 'examples'), extra_sources=('tests/compose', 'examples'),
          scripts=COMPOSE_SCRIPTS),
    Suite('dummy', ('tests/dummy',), extra_sources=('tests/dummy',), scripts=('tests/dummy/parity.py',)),
    Suite('categorical', ('tests/categorical_parity.py',), scripts=('tests/categorical_parity.py',)),
]}


# ------------------------------------------------------------- selection

def _under(rel: str, roots: tuple[str, ...]) -> bool:
    return any(rel == r or rel.startswith(r.rstrip('/') + '/') for r in roots)


def _programs(suite: Suite) -> list[Path]:
    """Mojo programs (with `main`) under the suite's roots, drivers included."""
    found = []
    for root in suite.roots:
        path = ROOT / root
        candidates = [path] if path.is_file() else (path.rglob('*.mojo') if path.is_dir() else [])
        for p in candidates:
            if p.suffix != '.mojo' or {'builds', 'benchmarks', 'references'} & set(p.relative_to(ROOT).parts):
                continue
            if re.search(r'^def main\(', p.read_text(errors='replace'), re.M):
                found.append(p)
    return found


def _generated_imports(suite: Suite) -> str:
    """`from moxie... import` lines that the suite's Python scripts write into programs."""
    lines = set()
    for root in suite.roots:
        path = ROOT / root
        files = [path] if path.is_file() else (path.rglob('*.py') if path.is_dir() else [])
        for p in files:
            if p.suffix == '.py' and 'builds' not in p.relative_to(ROOT).parts:
                lines.update(re.findall(r'(from moxie[\w.]* import [\w, ]+|import moxie[\w.]*)', p.read_text(errors='replace')))
    return '\n'.join(sorted(lines))


def select(suites: list[Suite], changed: list[str]) -> list[Suite]:
    if affected.is_global(changed):
        print(f'affected: toolchain/manifest/assembler change; selecting all {len(suites)} suites')
        return suites
    nodes, deleted = affected.changed_nodes(changed)
    graph = affected.Graph()
    graph.prime()
    # Any non-doc change under a suite's own roots selects it, Mojo included:
    # family runners may resolve their programs through a family-local manifest.
    other = [c for c in changed if not c.endswith('.md')]
    kept = []
    with tempfile.TemporaryDirectory() as tmp:
        for suite in suites:
            hit = any(_under(c, suite.roots) for c in other)
            if not hit and nodes:
                for program in _programs(suite):
                    test = run_tests.Test('parity', program, False)
                    if graph.hit(program, run_tests.includes(test), nodes, deleted):
                        hit = True
                        break
            if not hit and nodes and (text := _generated_imports(suite)):
                synthetic = Path(tmp) / f'{suite.name}.mojo'
                synthetic.write_text(text + '\n')
                hit = graph.hit(synthetic, ['-I', str(run_tests.DEPS)], nodes, deleted)
            if hit:
                kept.append(suite)
    print(f'affected: {len(changed)} changed files reach {len(kept)} of {len(suites)} parity suites')
    return kept


# ------------------------------------------------------------------ build

def _root_sources(suite: Suite) -> list[Path]:
    sources: list[Path] = []
    if suite.checks:
        module = importlib.import_module(suite.checks)
        examples = getattr(module, 'EXAMPLES', [])
        if isinstance(examples, Path):  # a directory: the checks module builds those itself
            examples = []
        sources += list(module.sources()) + list(examples)
    for extra in suite.extra_sources:
        path = ROOT / extra
        sources += [p for p in path.rglob('*.mojo') if not {'negative', 'compile_fail', 'support', 'builds'} & set(p.relative_to(ROOT).parts)
                    and re.search(r'^def main\(', p.read_text(errors='replace'), re.M)]
    return sorted(dict.fromkeys(p.resolve() for p in sources))


def _compile_legacy(source: Path, namespace: str, compiler: str) -> tuple[Path, bool, str]:
    """Compile to builds/<path> (where the parity scripts look), cached by key."""
    test = run_tests.Test('parity', source, False)
    binary = ROOT / 'builds' / test.rel.with_suffix('')
    stamp = binary.with_suffix('.parity-key')
    key = run_tests.cache_key(test, namespace, compiler)
    if binary.exists() and stamp.exists() and stamp.read_text() == key:
        return source, True, ''
    binary.parent.mkdir(parents=True, exist_ok=True)
    proc = run_tests.run(['mojo', 'build', *run_tests.FLAGS, *run_tests.includes(test), source, '-o', binary],
                         capture_output=True, text=True, timeout=run_tests.COMPILE_TIMEOUT)
    if proc.returncode:
        stamp.unlink(missing_ok=True)
        first = next((l for l in (proc.stdout + proc.stderr).splitlines() if 'error:' in l), 'compile failed')
        return source, False, first
    stamp.write_text(key)
    return source, True, ''


def build_root_suites(suites: list[Suite], jobs: int) -> dict[str, str]:
    """Compile every root suite's programs once; return suite -> first error."""
    wanted = {s.name: _root_sources(s) for s in suites if s.checks or s.extra_sources}
    sources = sorted({p for ps in wanted.values() for p in ps})
    if not sources:
        return {}
    namespace = run_tests.assemble()
    compiler = run_tests.run(['mojo', '--version'], capture_output=True, text=True).stdout.strip()
    print(f'building {len(sources)} programs for {len(wanted)} root suites, {jobs} parallel')
    failed: dict[Path, str] = {}
    with futures.ThreadPoolExecutor(jobs) as pool:
        for source, ok, detail in pool.map(lambda s: _compile_legacy(s, namespace, compiler), sources):
            if not ok:
                failed[source] = detail
                print(f'  FAIL compile {source.relative_to(ROOT)}: {detail[:200]}')
    return {name: next(f'{p.relative_to(ROOT)}: {failed[p]}' for p in ps if p in failed)
            for name, ps in wanted.items() if any(p in failed for p in ps)}


# -------------------------------------------------------------------- run

def run_suite(suite: Suite) -> tuple[Suite, str, float, str]:
    start = time.time()
    missing = [r for r in suite.requires if not (ROOT / r).exists()]
    if missing:
        return suite, 'SKIP', 0.0, f'missing {", ".join(missing)}; prepare with: {suite.prepare}'
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f'{suite.name}.log'
    with log.open('w') as out:
        def run(*args, **kwargs):
            kwargs.pop('check', None)
            out.write(f'$ {" ".join(map(str, args))}\n')
            out.flush()
            return subprocess.run([str(a) for a in args], cwd=kwargs.pop('cwd', ROOT), env=ENV,
                                  stdout=out, stderr=subprocess.STDOUT, check=True, **kwargs)
        try:
            if suite.command:
                run(*suite.command)
            if suite.checks:
                importlib.import_module(suite.checks).parity(run)
            for script in suite.scripts:
                run(PY, ROOT / script)
            status, detail = 'PASS', ''
        except Exception as exc:  # noqa: BLE001 - report every suite failure the same way
            status, detail = 'FAIL', f'{type(exc).__name__}: {exc}'[:300]
    if status == 'FAIL':
        tail = [l for l in log.read_text(errors='replace').splitlines() if l.strip()][-1:]
        detail = (tail[0][:300] if tail else detail)
    return suite, status, time.time() - start, detail


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('suites', nargs='*', help='suite names (default: all)')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--affected', action='store_true', help='only suites a change reaches')
    parser.add_argument('--base', default='HEAD')
    parser.add_argument('--files', nargs='+', help='treat these repo-relative paths as changed')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('-j', '--jobs', type=int, default=2, help='suites run in parallel (default 2)')
    args = parser.parse_args()

    unknown = [s for s in args.suites if s not in SUITES]
    if unknown:
        raise SystemExit(f'unknown suite(s): {", ".join(unknown)}; see --list')
    suites = [SUITES[s] for s in args.suites] if args.suites else list(SUITES.values())
    if args.list:
        for s in suites:
            needs = f'  needs {", ".join(s.requires)}' if s.requires else ''
            print(f'{s.name:26} {", ".join(s.roots[:2])}{needs}')
        return 0
    if args.affected:
        suites = select(suites, args.files or affected.changed_files(args.base))
    if args.dry_run or not suites:
        print('\n'.join(s.name for s in suites) or 'no parity suites selected')
        return 0

    started = time.time()
    compile_failures = build_root_suites(suites, run_tests.default_jobs())
    results = []
    runnable = [s for s in suites if s.name not in compile_failures]
    for name, detail in compile_failures.items():
        results.append((SUITES[name], 'FAIL', 0.0, f'compile: {detail}'))
        print(f'FAIL {name:26} compile: {detail[:200]}', flush=True)
    with futures.ThreadPoolExecutor(max(1, args.jobs)) as pool:
        for suite, status, seconds, detail in pool.map(run_suite, runnable):
            results.append((suite, status, seconds, detail))
            print(f'{status} {suite.name:26} {seconds:7.0f}s' + (f'  [{detail}]' if detail else ''), flush=True)
    failed = [r for r in results if r[1] == 'FAIL']
    skipped = [r for r in results if r[1] == 'SKIP']
    print(f'\n{len(results) - len(failed) - len(skipped)} passed, {len(failed)} failed, {len(skipped)} skipped '
          f'in {time.time() - started:.0f}s (logs: {LOGS.relative_to(ROOT)})')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
