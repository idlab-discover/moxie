"""FFT differential comparison against numpy.fft and an exactly summed DFT.

Tolerance: a length-n FFT in precision eps has normwise error O(eps log n)
(Bluestein adds a constant factor through its length-M convolution), so each
row must satisfy ||native - numpy||_inf <= 8 * eps * log2(M) * ||x||_2 * s,
with s the norm scale; the same bound is checked against a math.fsum DFT
reference so NumPy is not the only oracle.
"""
import json, math, subprocess, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'builds/tests/_linalg'  # native drivers, built by `pixi run parity linalg`
ORACLE = ROOT / 'references/mojo-linalg'  # compiled LAPACK/Eigen drivers; docs/utils/linalg-validation.md
rng = np.random.default_rng(20260925)
worst = {32: 0.0, 64: 0.0}
cases = 0


def exact_dft(x, inverse):
    n = len(x); sign = 1 if inverse else -1
    out = []
    for k in range(n):
        terms_re, terms_im = [], []
        for j in range(n):
            angle = sign * 2 * math.pi * ((j * k) % n) / n
            c, s = math.cos(angle), math.sin(angle)
            terms_re += [x[j].real * c, -x[j].imag * s]
            terms_im += [x[j].real * s, x[j].imag * c]
        out.append(complex(math.fsum(terms_re), math.fsum(terms_im)))
    return np.array(out)


def native(bits, op, norm, x):
    with tempfile.NamedTemporaryFile('w', suffix='.txt', dir=BUILD, delete=False) as f:
        f.write(f'{bits} {op} {norm} {x.shape[0]} {x.shape[1]}\n')
        f.write(' '.join(f'{float(v.real)!r} {float(v.imag)!r}' for v in x.ravel()))
    out = subprocess.check_output([BUILD/'fft_driver', f.name], text=True)
    Path(f.name).unlink()
    values = np.array(out.split(), dtype=float).reshape(-1, 2)
    return (values[:, 0] + 1j * values[:, 1]).reshape(x.shape)


sizes = [1, 2, 3, 4, 5, 7, 8, 11, 12, 16, 25, 31, 32, 60, 64, 97, 100, 128, 243, 256, 1000, 1024]
for bits, real, cplx in ((32, np.float32, np.complex64), (64, np.float64, np.complex128)):
    eps = np.finfo(real).eps
    for n in sizes:
        for kind in ('complex', 'real', 'scaled'):
            x = rng.standard_normal((3, n)) + (1j * rng.standard_normal((3, n)) if kind != 'real' else 0)
            if kind == 'scaled':
                x *= 1e8
            x = x.astype(cplx)
            for op in ('fft', 'ifft'):
                for norm in ('backward', 'ortho', 'forward'):
                    got = native(bits, op, norm, x)
                    want = getattr(np.fft, op)(x, norm=norm)
                    assert want.dtype == cplx, want.dtype
                    m = n if n & (n - 1) == 0 else 1 << (2 * n - 2).bit_length()
                    scale = {'backward': 1 / n if op == 'ifft' else 1, 'ortho': n ** -0.5, 'forward': 1 if op == 'ifft' else 1 / n}[norm]
                    for r in range(3):
                        bound = 8 * eps * max(1, math.log2(m)) * np.linalg.norm(x[r].astype(np.complex128)) * scale
                        error = float(np.max(np.abs(got[r] - want[r])))
                        assert error <= bound, (bits, n, kind, op, norm, error, bound)
                        worst[bits] = max(worst[bits], error / bound)
                        if n <= 128 and r == 0 and norm == 'backward':
                            exact = exact_dft(x[r].astype(np.complex128), op == 'ifft') * scale
                            assert float(np.max(np.abs(got[r] - exact))) <= bound, (bits, n, kind, op, 'exact')
                    cases += 1
report = dict(cases=cases, sizes=sizes, numpy=np.__version__, worst_error_over_bound=worst)
(BUILD/'fft-parity.json').write_text(json.dumps(report, indent=2) + '\n')
print('PASS FFT parity', report)
