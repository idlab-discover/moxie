"""Random projection gates against Moxie's live assembled sources."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests/random_projection'
DEPS = ROOT / 'builds/deps'


def sources():
    return sorted(TESTS.glob('*.mojo'))


def test(run, executable):
    for source in sources():
        if source.stem not in ('parity_runner', 'gaussian_parity_runner', 'benchmark'):
            run(executable(source))
    for name in ['random_projection', 'gaussian_projection']:
        run(executable(ROOT / f'examples/{name}.mojo'))
    for name, marker in [('mixed_dtype', 'cannot be converted')]:
        result = subprocess.run(['mojo', 'build', '-I', str(DEPS),
                                 str(TESTS / 'compile_fail' / f'{name}.mojo'),
                                 '-o', str(ROOT / 'builds/invalid-random_projection')],
                                capture_output=True, text=True)
        (ROOT / f'builds/random_projection-{name}.log').write_text(result.stdout + result.stderr)
        assert result.returncode and marker in result.stdout + result.stderr, result.stderr
    print('PASS: random_projection contracts and negative checks')


def parity(run):
    run(sys.executable, TESTS / 'check_parity.py')
    run(sys.executable, TESTS / 'gaussian_parity.py')


if __name__ == '__main__':
    import check
    action = sys.argv[1]
    if action in ('build', 'test', 'parity'):
        check.run(sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
                  '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS)
        check.run('mojo', 'precompile', DEPS / 'moxie', '-I', DEPS, '-o', ROOT / 'builds/moxie.mojoc')
        for source in sources() + [ROOT / 'examples/random_projection.mojo', ROOT / 'examples/gaussian_projection.mojo']:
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
