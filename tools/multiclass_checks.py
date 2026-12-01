"""Multiclass gates against Moxie's live assembled sources."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests/multiclass'
DEPS = ROOT / 'builds/deps'


def sources():
    return sorted(TESTS.glob('test_*.mojo'))


def test(run, executable):
    for source in sources():
        run(executable(source))
    run(executable(TESTS / 'test_discrete_nb_component.mojo'), 'serialized')
    for name in ['multiclass_estimator', 'multiclass_one_vs_rest', 'multiclass_one_vs_one', 'multiclass_output_code']:
        run(executable(ROOT / f'examples/{name}.mojo'))
    for name, marker in [
        ('output_code_plain_regressor', 'component needs decision_function or predict_proba'),
        ('ovo_missing_partial_fit', "invalid call to 'partial_fit': violated constraint"),
        ('ovr_missing_partial_fit', "invalid call to 'partial_fit': violated constraint"),
        ('ovr_regressor_no_decision', "invalid call to 'decision_function': violated constraint"),
        ('ovr_regressor_no_proba', "invalid call to 'predict_proba': violated constraint"),
        ('output_code_mutable_rng', "value passed to 'random_state' cannot be converted from 'RandomState' to 'Optional[Int]'"),
        ('output_code_component_target', 'OutputCodeClassifier component Input must be NDArray[dtype]'),
        ('output_code_no_proba', "has no attribute 'predict_proba'"),
        ('output_code_no_decision', "has no attribute 'decision_function'"),
        ('missing_predict', "required function 'predict' is not implemented"),
        ('ovr_missing_proba', "invalid call to 'predict_proba': violated constraint"),
        ('ovr_missing_decision', "invalid call to 'decision_function': violated constraint"),
        ('ovr_component_target', 'component Input must be NDArray[dtype]'),
        ('ovo_no_proba', "has no attribute 'predict_proba'"),
        ('ovo_component_target', 'OneVsOneClassifier component Input must be NDArray[dtype]'),
        ('output_code_no_partial_fit', "has no attribute 'partial_fit'"),
    ]:
        result = subprocess.run(['mojo', 'build', '-I', str(DEPS), '-I', str(TESTS),
                                 str(TESTS / 'compile_fail' / f'{name}.mojo'),
                                 '-o', str(ROOT / 'builds/invalid-multiclass')],
                                capture_output=True, text=True)
        (ROOT / f'builds/multiclass-{name}.log').write_text(result.stdout + result.stderr)
        assert result.returncode and marker in result.stdout + result.stderr, result.stderr
    print('PASS: multiclass contracts and negative checks')


def parity(run):
    for name in ('ovr', 'ovr_partial_fit', 'ovo', 'ovo_partial_fit', 'output_code', 'string_labels', 'pairwise', 'production'):
        run(ROOT / 'builds/reference-env/bin/python', TESTS / f'{name}_parity.py')


if __name__ == '__main__':
    import check
    action = sys.argv[1]
    if action in ('build', 'test', 'parity'):
        check.run(sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
                  '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS)
        check.run('mojo', 'precompile', DEPS / 'moxie', '-I', DEPS, '-o', ROOT / 'builds/moxie.mojoc')
        for source in sources() + sorted((ROOT / 'examples').glob('multiclass_*.mojo')):
            binary = check.executable(source)
            binary.parent.mkdir(parents=True, exist_ok=True)
            check.run('mojo', 'build', '-O3', '--fp-mode=contract=off', '-I', DEPS,
                      '-I', TESTS, '-I', ROOT / 'examples', source, '-o', binary)
    if action in ('test', 'test-only'):
        test(check.run, check.executable)
    elif action in ('parity', 'parity-only'):
        parity(check.run)
    elif action != 'build':
        raise ValueError(action)
