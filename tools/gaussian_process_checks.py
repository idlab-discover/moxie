"""Gaussian-process validation against Moxie's live assembled sources."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests/gaussian_process'
DEPS = ROOT / 'builds/deps'
FLAGS = ('-O3', '--fp-mode=contract=off')
EXAMPLES = [ROOT / 'examples/gaussian_process.mojo', ROOT / 'examples/gaussian_process_kernels.mojo']


def sources():
    return [p for p in sorted(TESTS.rglob('*.mojo'))
            if not {'negative'}.intersection(p.relative_to(TESTS).parts)]


def test(run, executable):
    for source in sources() + EXAMPLES:
        if source.stem not in ('benchmark', 'gpc_driver', 'gpr_driver', 'kernel_driver', 'pairwise_driver'):
            run(executable(source))
    for name, diagnostic in [('missing_predict', "required function 'predict' is not implemented"),
                             ('missing_kernel', 'diag')]:
        result = subprocess.run(['mojo', 'build', '-I', str(DEPS), str(TESTS / 'negative' / f'{name}.mojo'),
                                 '-o', str(ROOT / 'builds/invalid-gp')], capture_output=True, text=True)
        assert result.returncode and diagnostic in result.stderr, result.stderr
    print('PASS: Gaussian-process contracts and negative checks')


def parity(run):
    for script in ('kernels/parity.py', 'kernels/pairwise_parity.py', 'regression/parity.py',
                   'regression/structured_parity.py', 'regression/vector_kernel_parity.py',
                   'regression/search_parity.py', 'classification/parity.py'):
        run(sys.executable, TESTS / script)


if __name__ == '__main__':
    import check
    action = sys.argv[1]
    if action in ('build', 'test', 'parity', 'classification'):
        check.run(sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
                  '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS)
        selected = (
            sorted((TESTS / 'classification').glob('*.mojo')) + [TESTS / 'regression/structured.mojo']
            if action == 'classification' else sources() + EXAMPLES
        )
        for source in selected:
            binary = check.executable(source)
            binary.parent.mkdir(parents=True, exist_ok=True)
            check.run('mojo', 'build', *FLAGS, '-I', DEPS, source, '-o', binary)
    if action in ('test', 'test-only'):
        test(check.run, check.executable)
    elif action in ('parity', 'parity-only'):
        parity(check.run)
    elif action == 'classification':
        check.run(check.executable(TESTS / 'classification/contracts.mojo'))
        check.run(sys.executable, TESTS / 'classification/parity.py')
        check.run(sys.executable, TESTS / 'regression/structured_parity.py')
    elif action != 'build':
        raise ValueError(action)
