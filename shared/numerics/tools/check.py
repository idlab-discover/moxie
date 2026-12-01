"""Build current shared numerical sources with the locked toolchain."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ASSEMBLY = ROOT.parent / 'assembly'

def verify():
    (ROOT / 'docs/private/numojo').mkdir(parents=True, exist_ok=True)
    target = ROOT / 'builds/deps'
    subprocess.run([sys.executable, str(ASSEMBLY / 'tools/assemble.py'),
                    '--consumer', str(ROOT), '--lock', str(ROOT / 'DEPENDENCIES.lock.json'),
                    '--output', str(target)], check=True)
    return target

def build(sources=None):
    deps = verify()
    if sources is None:
        sources = sorted((ROOT / 'tests').glob('*.mojo')) + sorted((ROOT / 'examples').glob('*.mojo'))
    for source in sources:
        subprocess.run(['mojo', 'build', '-O3', '-I', str(deps), '-I', str(ROOT/'tests'), str(source), '-o', str(ROOT/'builds'/source.stem)], check=True)

if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'pow-accuracy':
        build([ROOT/'tests/pow_driver.mojo'])
        subprocess.run([sys.executable, str(ROOT/'tests/pow_accuracy.py')], check=True)
        sys.exit(0)
    build()
    if action == 'test':
        subprocess.run([str(ROOT/'builds/contracts')], check=True)
        subprocess.run([str(ROOT/'builds/edges')], check=True)
        subprocess.run([str(ROOT/'builds/exchange')], check=True)
        subprocess.run([sys.executable, str(ROOT/'tests/negative_contracts.py')], check=True)
    elif action == 'parity':
        subprocess.run([sys.executable, str(ROOT/'tests/parity.py')], check=True)
