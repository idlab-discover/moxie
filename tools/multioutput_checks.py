"""Multioutput gates against Moxie's live assembled sources."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests/multioutput'
DEPS = ROOT / 'builds/deps'


def sources():
    return sorted(TESTS.glob('test_*.mojo'))


def test(run, executable):
    for source in sources():
        run(executable(source))
    run(executable(ROOT / 'examples/multioutput.mojo'))
    for name, markers in [
        ('missing_predict', ("required function 'predict'",)),
        ('missing_probability', ('ProbabilityPredictor',)),
        ('missing_weighted_fit', ('WeightedSupervisedEstimator',)),
        ('missing_incremental', ('IncrementalRegressor',)),
        ('missing_decision', ('DecisionFunction',)),
        ('independent_chain_fields', (
            "has no attribute 'classes_'", "has no attribute 'order_'",
        )),
    ]:
        result = subprocess.run(['mojo', 'build', '-I', str(DEPS), '-I', str(TESTS),
                                 str(TESTS / 'compile_fail' / f'{name}.mojo'),
                                 '-o', str(ROOT / 'builds/invalid-multioutput')],
                                capture_output=True, text=True)
        output = result.stdout + result.stderr
        (ROOT / f'builds/multioutput-{name}.log').write_text(output)
        assert result.returncode and all(marker in output for marker in markers), output
    print('PASS: multioutput contracts and negative checks')


def parity(run):
    run(ROOT / 'builds/reference-env/bin/python', TESTS / 'parity.py')


if __name__ == '__main__':
    import check
    action = sys.argv[1]
    if action in ('build', 'test', 'parity'):
        check.run(sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
                  '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS)
        check.run('mojo', 'precompile', DEPS / 'moxie', '-I', DEPS, '-o', ROOT / 'builds/moxie.mojoc')
        for source in sources() + [ROOT / 'examples/multioutput.mojo']:
            binary = check.executable(source)
            binary.parent.mkdir(parents=True, exist_ok=True)
            check.run('mojo', 'build', '-O3', '--fp-mode=contract=off', '-I', DEPS,
                      '-I', TESTS, source, '-o', binary)
    if action in ('test', 'test-only'):
        test(check.run, check.executable)
    elif action in ('parity', 'parity-only'):
        parity(check.run)
    elif action != 'build':
        raise ValueError(action)
