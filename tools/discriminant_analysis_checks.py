"""Discriminant analysis gates against Moxie's live assembled sources."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests/discriminant_analysis'
DEPS = ROOT / 'builds/deps'


def sources():
    return sorted(TESTS.glob('*.mojo'))


def test(run, executable):
    for source in sources():
        if source.stem not in ('parity_runner', 'benchmark'):
            run(executable(source))
    run(executable(ROOT / 'examples/discriminant_analysis.mojo'))
    for name, marker in [('covariance_without_trait', 'CovarianceEstimator'),
                         ('qda_transform', 'transform'),
                         ('missing_predict', "required function 'predict' is not implemented"),
                         ('partial_fit', 'partial_fit')]:
        result = subprocess.run(['mojo', 'build', '-I', str(DEPS),
                                 str(TESTS / 'compile_fail' / f'{name}.mojo'),
                                 '-o', str(ROOT / 'builds/invalid-discriminant')],
                                capture_output=True, text=True)
        (ROOT / f'builds/discriminant-{name}.log').write_text(result.stdout + result.stderr)
        assert result.returncode and marker in result.stdout + result.stderr, result.stderr
    print('PASS: discriminant contracts and negative checks')


def parity(run):
    run(sys.executable, TESTS / 'parity.py')


if __name__ == '__main__':
    import check
    action = sys.argv[1]
    if action in ('build', 'test', 'parity'):
        check.run(sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
                  '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS)
        check.run('mojo', 'precompile', DEPS / 'moxie', '-I', DEPS, '-o', ROOT / 'builds/moxie.mojoc')
        for source in sources() + [ROOT / 'examples/discriminant_analysis.mojo']:
            binary = check.executable(source)
            binary.parent.mkdir(parents=True, exist_ok=True)
            check.run('mojo', 'build', '-O3', '--fp-mode=contract=off', '-I', DEPS,
                      '-I', TESTS, '-I', ROOT / 'tests/compose/support', source, '-o', binary)
    if action in ('test', 'test-only'):
        test(check.run, check.executable)
    elif action in ('parity', 'parity-only'):
        parity(check.run)
    elif action != 'build':
        raise ValueError(action)
