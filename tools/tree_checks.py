"""Tree contracts and pinned-source parity."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests/tree'
DEPS = ROOT / 'builds/deps'
OUTPUT = ROOT / 'builds/tree'
FLAGS = ('-O3', '--fp-mode=contract=off')


def run(*args):
    subprocess.run(list(map(str, args)), cwd=ROOT, check=True)


def sources():
    return sorted(TESTS.glob('*.mojo')) + sorted(TESTS.glob('storage/*.mojo')) + sorted(TESTS.glob('criteria/*.mojo'))


def executable(source):
    return OUTPUT / source.relative_to(TESTS).with_suffix('')


def compile_storage(source, output):
    run('mojo', 'build', *FLAGS, '-I', DEPS, source, '-o', output)


def build(run):
    for source in sources():
        binary = executable(source)
        binary.parent.mkdir(parents=True, exist_ok=True)
        run('mojo', 'build', *FLAGS, '-I', DEPS, '-I', TESTS, source, '-o', binary)
    for name in ('tree', 'tree_forest_members'):
        binary = ROOT / f'builds/examples/{name}'
        binary.parent.mkdir(parents=True, exist_ok=True)
        run('mojo', 'build', *FLAGS, '-I', DEPS, ROOT / f'examples/{name}.mojo', '-o', binary)


def native_test(run):
    for source in sources():
        if source.stem.startswith('test_') or (
            source.parent.name in ('storage', 'criteria')
            and source.stem not in ('parity_driver', 'benchmark')
        ):
            run(executable(source))
    for name in ('tree', 'tree_forest_members'):
        run(ROOT / f'builds/examples/{name}')
    for name, marker in [('missing_predict', "required function 'predict'"),
                         ('dense_path', 'decision_path'), ('regressor_probability', 'predict_proba')]:
        result = subprocess.run(['mojo', 'build', '-I', str(DEPS),
            str(TESTS / 'compile_fail' / f'{name}.mojo'), '-o', str(OUTPUT / 'invalid')],
            capture_output=True, text=True)
        (OUTPUT / f'{name}.log').write_text(result.stderr)
        assert result.returncode and marker in result.stderr, result.stderr
    run(sys.executable, TESTS / 'storage/negative.py')


def test(run):
    native_test(run)
    print('PASS: tree contracts, storage, criteria and exports')


def parity(run):
    python = OUTPUT / 'oracle-env/bin/python'
    if not python.is_file():
        raise RuntimeError('Run pixi run tree-prepare-oracle first')
    # Verify source provenance before every comparison suite, including member bitwise checks.
    for source in [TESTS / 'parity.py', *sorted(TESTS.glob('*_parity.py'))]:
        run(python, source)
    for engine in ('storage', 'criteria'):
        run(sys.executable, TESTS / engine / 'parity.py')


if __name__ == '__main__':
    import check
    action = sys.argv[1]
    if action in ('build', 'test', 'parity'):
        check.run(sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
                  '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS)
        check.run('mojo', 'precompile', DEPS / 'moxie', '-I', DEPS, '-o', ROOT / 'builds/moxie.mojoc')
        build(check.run)
    if action in ('test', 'test-only'):
        test(check.run)
    elif action == 'native-only':
        native_test(check.run)
    elif action in ('parity', 'parity-only'):
        parity(check.run)
    elif action != 'build':
        raise ValueError(action)
