"""Compare the native incomplete gamma driver with persisted SciPy values."""
import json, math, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / 'builds/tests/_special'
# Relative tolerance: both sides are double precision; the prefactor
# x^a e^-x / Gamma(a) loses about a*|log x|*eps, bounded below for these shapes.
TOLERANCE = 5e-13


def main():
    data = json.loads((HERE / 'fixtures/incomplete_gamma.json').read_text())
    cases = data['cases']
    path = BUILD / 'incomplete-gamma-cases.txt'
    path.write_text(''.join(f"{c['op']} {c['a']!r} {c['x']!r}\n" for c in cases))
    out = subprocess.run([str(BUILD / 'incomplete_gamma_driver'), str(path)],
                         check=True, capture_output=True, text=True).stdout.split()
    assert len(out) == len(cases), (len(out), len(cases))
    worst = 0.0
    for case, text in zip(cases, out):
        actual, expected = float(text), case['expected']
        if math.isinf(expected):
            assert actual == expected, (case, actual)
            continue
        # Absolute floor for probabilities: tails below 1e-300 are compared absolutely.
        scale = max(abs(expected), 1e-300 if case['op'].endswith('inv') else 1e-280)
        error = abs(actual - expected) / scale
        worst = max(worst, error)
        assert error <= TOLERANCE, (case, actual, error)
    print(f"PASS {len(cases)} incomplete gamma cases vs {data['generator']}; worst relative error {worst:.2e}")


if __name__ == '__main__':
    main()
