"""Build and validate Moxie's dense cross-decomposition implementations."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests/cross_decomposition'
DEPS = ROOT / 'builds/deps'
FLAGS = ('-O3', '--fp-mode=contract=off')
EXAMPLES = [ROOT / 'examples' / f'{name}.mojo' for name in
            ('cross_decomposition', 'cross_decomposition_svd', 'cross_decomposition_blocks')]


def sources():
    return [p for p in sorted(TESTS.rglob('*.mojo'))
            if not {'negative'}.intersection(p.relative_to(TESTS).parts)]


def test(run, executable):
    for source in sources() + EXAMPLES:
        if source.stem not in ('benchmark', 'parity_runner'):
            run(executable(source))
    for capability, diagnostic in [('predict', "'PLSSVD' value has no attribute 'predict'"),
                                   ('score', "'PLSSVD' value has no attribute 'score'"),
                                   ('inverse_transform', "'PLSSVD' value has no attribute 'inverse_transform'"),
                                   ('missing_engine_method', "required function 'rotations'")]:
        source = TESTS / 'negative' / f'{capability}.mojo'
        result = subprocess.run(['mojo', 'build', '-I', str(DEPS), str(source),
                                 '-o', str(ROOT / 'builds/invalid-cross-decomposition')],
                                capture_output=True, text=True)
        assert result.returncode and diagnostic in result.stderr, result.stderr
    print('PASS: cross-decomposition contracts and exclusions')


def parity(run):
    for child in ('pls', 'plssvd'):
        run(sys.executable, TESTS / child / 'parity.py')


def build(run, executable):
    for source in sources() + EXAMPLES:
        binary = executable(source)
        binary.parent.mkdir(parents=True, exist_ok=True)
        run('mojo', 'build', *FLAGS, '-I', DEPS, source, '-o', binary)


if __name__ == '__main__':
    import check
    action = sys.argv[1]
    if action in ('build', 'test', 'parity'):
        check.run(sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
                  '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS)
        build(check.run, check.executable)
    if action in ('test', 'test-only'):
        test(check.run, check.executable)
    elif action in ('parity', 'parity-only'):
        parity(check.run)
    elif action != 'build':
        raise ValueError(action)
