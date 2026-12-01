"""Build current shared sources; Python is validation tooling only."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ASSEMBLY = ROOT.parent / 'assembly'


def run(*args):
    subprocess.run([str(a) for a in args], cwd=ROOT, check=True)


def assemble(consumer):
    run(sys.executable, ASSEMBLY / 'tools/consume.py', '--consumer', consumer,
        '--lock', consumer / 'DEPENDENCIES.lock.json',
        '--tool', ASSEMBLY / 'tools/assemble.py')


def build():
    assemble(ROOT)
    run('mojo', 'precompile', '-I', ROOT / 'builds/deps', ROOT / 'src/moxie', '-o', ROOT / 'builds/linalg.mojoc')
    run('mojo', 'build', '-O3', '-I', ROOT / 'builds/deps', ROOT / 'tests/contracts.mojo', '-o', ROOT / 'builds/contracts')
    run('mojo', 'build', '-O3', '--fp-mode=contract=off', '-I', ROOT / 'builds/deps',
        ROOT / 'tests/symmetric_eigh.mojo', '-o', ROOT / 'builds/symmetric_eigh')
    run('mojo', 'build', '-O3', '-I', ROOT / 'builds/deps', ROOT / 'tests/driver.mojo', '-o', ROOT / 'builds/driver')
    run('mojo', 'build', '-O3', '-I', ROOT / 'builds/deps', ROOT / 'tests/benchmark.mojo', '-o', ROOT / 'builds/benchmark')


def main():
    build()
    if sys.argv[1] == 'test':
        run(ROOT / 'builds/contracts')
        run(ROOT / 'builds/symmetric_eigh')
        rejected = subprocess.run(['mojo', 'build', '-I', str(ROOT/'builds/deps'),
                                   str(ROOT/'tests/negative/dtype.mojo'), '-o', str(ROOT/'builds/unsupported')],
                                  capture_output=True, text=True)
        assert rejected.returncode != 0 and 'Float32 or Float64' in rejected.stderr
        print('PASS unsupported dtype rejected explicitly')
    elif sys.argv[1] == 'parity':
        run(sys.executable, ROOT / 'tests/parity.py')


if __name__ == '__main__':
    main()
