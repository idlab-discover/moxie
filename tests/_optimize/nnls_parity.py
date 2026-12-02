"""NNLS parity: native Mojo vs SciPy 1.18.1 __nnls compiled locally from references/scipy.

Fixtures are generated deterministically (Python `random`, seed 20260925) and
written to builds/traces/nnls/; both drivers read the same file. Float64
must reproduce SciPy's status and inner-pass count exactly and x/rnorm to 1e-9
(relative to the problem scale; only dot/norm summation order differs). Float32
inputs are solved in Float64 internally and rounded on output, so they are
compared to the Float64 reference computed on the same Float32-rounded data
within Float32 rounding (5e-5 relative)."""
import json
import math
import os
import random
import struct
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / 'builds/tests/_optimize'  # native drivers, built by `pixi run parity optimize`
ORACLE = ROOT / 'references/mojo-optimize'  # tests/_optimize/reference/build.py

LIMITS = {'float64': (1e-9, 1e-9), 'float32': (5e-5, 5e-5)}


def f32(value):
    return struct.unpack('f', struct.pack('f', value))[0]


def problems():
    rng = random.Random(20260925)
    cases = []
    def dense(name, m, n, scale=1.0, shift=0.0):
        A = [[rng.gauss(0, 1) * scale for _ in range(n)] for _ in range(m)]
        b = [rng.gauss(shift, 1) * scale for _ in range(m)]
        cases.append((name, A, b))
    for index in range(4):
        dense(f'tall-{index}', 20, 5)
    for index in range(3):
        dense(f'wide-{index}', 6, 12)
    dense('square', 8, 8)
    dense('positive-shift', 15, 6, shift=3.0)
    dense('large-scale', 12, 4, scale=1e6)
    dense('small-scale', 12, 4, scale=1e-6)
    A = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(10)]
    for row in A:
        row[5] = row[0]  # duplicate column
        row[4] = 0.0     # zero column
    cases.append(('rank-deficient', A, [rng.gauss(0, 1) for _ in range(10)]))
    cases.append(('documented', [[1, 0], [1, 0], [0, 1]], [2, 1, 1]))
    cases.append(('all-negative', [[1, 0], [1, 0], [0, 1]], [-1, -1, -1]))
    cases.append(('single', [[1.0]], [-2.0]))
    # Nonnegative-design problems exercise many interpolation (removal) steps.
    A = [[abs(rng.gauss(0, 1)) for _ in range(10)] for _ in range(30)]
    signs = [1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 1.5, -1.5, 0.25, 3.0]
    cases.append(('positive-design', A, [sum(a * c for a, c in zip(row, signs)) + 0.1 * rng.gauss(0, 1) for row in A]))
    return cases


def write(path, cases, rounding):
    lines = [str(len(cases))]
    for _, A, b in cases:
        lines.append(f'{len(A)} {len(A[0])}')
        lines.append(' '.join(repr(rounding(v)) for row in A for v in row))
        lines.append(' '.join(repr(rounding(v)) for v in b))
    path.write_text('\n'.join(lines) + '\n')


def verify():
    folder = BUILD / 'traces/nnls'
    folder.mkdir(parents=True, exist_ok=True)
    cases = problems()
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
    report = []
    for dtype, rounding in (('float64', float), ('float32', f32)):
        data = folder / f'problems-{dtype}.txt'
        write(data, cases, rounding)
        reference = subprocess.check_output([str(ORACLE / 'nnls-reference'), str(data)], text=True, env=env).splitlines()
        native = [line for line in subprocess.check_output([str(BUILD / 'nnls_driver'), str(data)], text=True).splitlines()
                  if line.startswith(dtype)]
        (folder / f'reference-{dtype}.txt').write_text('\n'.join(reference) + '\n')
        (folder / f'native-{dtype}.txt').write_text('\n'.join(native) + '\n')
        assert len(reference) == len(native) == len(cases)
        rtol, atol = LIMITS[dtype]
        for (name, A, b), ref, got in zip(cases, reference, native):
            ref = ref.split(); got = got.split()[1:]
            status, passes = int(ref[0]), int(ref[1])
            assert int(got[0]) == status, (dtype, name, ref, got)
            if dtype == 'float64':
                assert int(got[1]) == passes, (dtype, name, 'passes', ref[1], got[1])
            scale = max(abs(v) for v in b) or 1.0
            xscale = max([abs(float(v)) for v in ref[3:]] + [1e-300])
            assert math.isclose(float(got[2]), float(ref[2]), rel_tol=rtol, abs_tol=atol * scale), (dtype, name, 'rnorm', ref[2], got[2])
            worst = 0.0
            for r, g in zip(ref[3:], got[3:]):
                error = abs(float(r) - float(g))
                worst = max(worst, error / xscale)
                assert error <= rtol * xscale + atol * xscale, (dtype, name, 'x', r, g)
                assert float(g) >= 0.0, (dtype, name, g)
            report.append(dict(problem=name, dtype=dtype, status=status, passes=passes,
                               native_passes=int(got[1]), max_relative_x_error=worst))
    (BUILD / 'nnls-parity-summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'NNLS parity passed: {len(cases)} problems x 2 dtypes vs SciPy 1.18.1 __nnls; '
          'Float64 status/passes exact, x and rnorm within 1e-9 relative.')


if __name__ == '__main__':
    verify()
