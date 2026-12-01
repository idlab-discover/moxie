"""Kernel feature-map gates against Moxie's assembled sources."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests/kernel_approximation'
DEPS = ROOT / 'builds/deps'
ALGORITHMS = ('fourier', 'additive_chi2', 'polynomial', 'nystroem')


def sources():
    return [p for p in sorted(TESTS.rglob('*.mojo'))
            if 'negative' not in p.parts and p.name != 'kernel_contract_fixture.mojo']


def test(run, executable):
    for source in sources():
        if source.stem != 'evaluate':
            run(executable(source))
    run(executable(ROOT / 'examples/kernel_approximation.mojo'))
    negative = [('missing_predict', "required function 'predict' is not implemented")]
    for name in ('sparse', 'predict', 'predict_skewed', 'predict_additive',
                 'predict_polynomial', 'predict_nystroem', 'partial_fit'):
        negative.append((name, '_sparse' if name == 'sparse' else ('predict' if name.startswith('predict') else name)))
    for name, diagnostic in negative:
        result = subprocess.run(['mojo', 'build', '-I', str(DEPS), str(TESTS / 'negative' / f'{name}.mojo'),
                                 '-o', str(ROOT / 'builds/invalid-kernel')], capture_output=True, text=True)
        (ROOT / f'builds/kernel-{name}.log').write_text(result.stderr)
        assert result.returncode and diagnostic in result.stderr, result.stderr
    print('PASS: kernel contracts and negative checks')


def parity(run):
    for algorithm in ALGORITHMS:
        (ROOT / 'docs/private' / algorithm).mkdir(parents=True, exist_ok=True)
        run(sys.executable, TESTS / algorithm / 'parity.py')


if __name__ == '__main__':
    import check
    action = sys.argv[1]
    if action in ('build', 'test', 'parity'):
        check.run(sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
                  '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS)
        for source in sources() + [ROOT / 'examples/kernel_approximation.mojo']:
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
