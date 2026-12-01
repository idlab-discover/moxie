"""Naive Bayes contracts and reference comparisons."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests/naive_bayes'
DEPS = ROOT / 'builds/deps'


def sources():
    return sorted(TESTS.glob('*.mojo')) + sorted(TESTS.glob('gaussian/*.mojo')) + [
        TESTS / 'counts/benchmark.mojo', TESTS / 'counts/kernels.mojo', TESTS / 'counts/tie_reproducer.mojo',
        TESTS / 'bernoulli/dependency_contract.mojo',
    ]


def test(run, executable):
    for source in sources():
        if source.stem != 'benchmark':
            run(executable(source))
    for name in ('naive_bayes', 'naive_bayes_counts'):
        run(executable(ROOT / f'examples/{name}.mojo'))
    for name, marker in [('missing_predict', "required function 'predict'"),
                          ('list_to_dense', 'validate_matrix'),
                          ('dense_normalization', 'log_normalize')]:
        result = subprocess.run(['mojo', 'build', '-I', str(DEPS),
            str(TESTS / 'compile_fail' / f'{name}.mojo'), '-o', str(ROOT / 'builds/invalid-naive-bayes')],
            capture_output=True, text=True)
        (ROOT / f'builds/naive-bayes-{name}.log').write_text(result.stderr)
        assert result.returncode and marker in result.stderr, result.stderr
    print('PASS: Naive Bayes contracts and rejection checks')


def parity(run):
    python = os.environ.get('SKLEARN_PYTHON', str(ROOT / 'builds/naive-bayes-reference-env/bin/python'))
    if not Path(python).is_file():
        raise RuntimeError('Install the pinned local scikit-learn in builds/naive-bayes-reference-env or set SKLEARN_PYTHON; see docs/naive_bayes/README.md')
    for relative in ('check_sklearn.py', 'gaussian/parity.py', 'counts/parity.py'):
        run(python, TESTS / relative)


if __name__ == '__main__':
    import check
    action = sys.argv[1]
    if action in ('build', 'test', 'parity'):
        check.run(sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
            '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS)
        check.run('mojo', 'precompile', DEPS / 'moxie', '-I', DEPS, '-o', ROOT / 'builds/moxie.mojoc')
        for source in sources() + [ROOT / 'examples/naive_bayes.mojo', ROOT / 'examples/naive_bayes_counts.mojo']:
            binary = check.executable(source)
            binary.parent.mkdir(parents=True, exist_ok=True)
            check.run('mojo', 'build', '-O3', '--fp-mode=contract=off', '-I', DEPS,
                      '-I', ROOT / 'examples', source, '-o', binary)
    if action in ('test', 'test-only'):
        test(check.run, check.executable)
    elif action in ('parity', 'parity-only'):
        parity(check.run)
    elif action != 'build':
        raise ValueError(action)
