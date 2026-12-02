"""Regenerate tests/fixtures/incomplete_gamma.json from SciPy (Cephes).

Maintenance only; parity reads the persisted fixture. Run with any Python that
has SciPy, e.g. `python tools/incomplete_gamma_reference.py`.
"""
import json
from pathlib import Path
import scipy
from scipy import special

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / 'builds/tests/_special'
SHAPES = [0.05, 0.3, 0.5, 1.0, 1.5, 2.5, 3.0, 5.0, 10.0, 25.0, 50.0, 150.0, 500.0]
SHAPES += [k / 2 for k in range(1, 41) if k / 2 not in SHAPES]
RATIOS = [1e-3, 0.1, 0.5, 0.9, 0.99, 1.0, 1.01, 1.1, 1.5, 2.0, 5.0, 20.0]
PROBABILITIES = [1e-12, 1e-6, 1e-3, 0.025, 0.1, 0.3, 0.5, 0.6, 0.75, 0.9, 0.975, 0.999, 1 - 1e-9]


def main():
    cases = []
    for a in SHAPES:
        for r in RATIOS:
            x = a * r
            cases.append(dict(op='gammainc', a=a, x=x, expected=float(special.gammainc(a, x))))
            cases.append(dict(op='gammaincc', a=a, x=x, expected=float(special.gammaincc(a, x))))
        for p in PROBABILITIES:
            cases.append(dict(op='gammaincinv', a=a, x=p, expected=float(special.gammaincinv(a, p))))
            cases.append(dict(op='gammainccinv', a=a, x=p, expected=float(special.gammainccinv(a, p))))
    data = dict(generator='scipy.special ' + scipy.__version__, cases=cases)
    (HERE / 'fixtures/incomplete_gamma.json').write_text(json.dumps(data, indent=1) + '\n')
    print(len(cases), 'cases from', data['generator'])


if __name__ == '__main__':
    main()
