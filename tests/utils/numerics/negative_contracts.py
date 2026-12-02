"""Approved edge contracts, then the expected failure probe for NuMojo's singleton-axis sum.

The caller-seeded RNG exclusion is the compile-fail case `negative/rng_seed.mojo`
(`pixi run test-fail utils`).
"""
from pathlib import Path
import subprocess
ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / 'builds/tests/utils/numerics'
out = ROOT / 'docs/private/numerics/numojo'
out.mkdir(parents=True, exist_ok=True)
subprocess.run([str(BUILD / 'edges')], check=True)
p = subprocess.run(['stdbuf', '-o0', str(BUILD / 'edges'), 'singleton'], capture_output=True, text=True)
(out / 'singleton-reduction.txt').write_text(p.stdout + p.stderr)
assert p.returncode != 0 and 'index 0 is out of bounds' in p.stdout + p.stderr
print('PASS: edge contracts; singleton upstream sum rejected')
