"""Compare dense design and Gram paths with the pinned scikit-learn solver."""
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from parity_io import FAMILY, REVISION, case_line, close, load_pinned, parse_results, pinned_code, verify_reference


def queue(first, second, n_samples=None, *, precompute=0, **options):
    kwargs = {
        "method": "lar",
        "positive": False,
        "max_iter": 500,
        "alpha_min": 0.0,
        "eps": np.finfo(float).eps,
        "return_path": True,
        **options,
    }
    with warnings.catch_warnings(record=True) as diagnostics:
        warnings.simplefilter("always", ConvergenceWarning)
        if n_samples is None:
            ref_gram = {-1: "auto", 0: None, 1: True}[precompute]
            alphas, active, coefs, n_iter = reference.lars_path(
                first, second, Gram=ref_gram, return_n_iter=True, **kwargs
            )
        else:
            alphas, active, coefs, n_iter = reference.lars_path_gram(
                second, first, n_samples=n_samples, return_n_iter=True, **kwargs
            )
    assert first.dtype == alphas.dtype == coefs.dtype
    bits = first.dtype.itemsize * 8
    warning_count = sum(issubclass(w.category, ConvergenceWarning) for w in diagnostics)
    ident = str(len(fixtures))
    if n_samples is None:
        params = {"design": 1, "precompute": precompute, **kwargs}
        arrays = {"X": first, "y": second}
    else:
        params = {"design": 0, "n_samples": n_samples, **kwargs}
        arrays = {"gram": first, "xy": second}
    for key in ("positive", "return_path"):
        params[key] = int(params[key])
    fixtures.append(case_line(ident, bits, params, arrays))
    expected[ident] = (bits, params, alphas, np.asarray(active), coefs, n_iter, warning_count)


def check(binary):
    work = FAMILY / "builds"
    work.mkdir(exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=work) as cases:
        cases.write("\n".join(fixtures))
        cases.flush()
        results = parse_results(subprocess.check_output([binary, cases.name], text=True))
    assert results.keys() == expected.keys()
    for ident, (bits, options, alphas, active, coefs, n_iter, warning_count) in expected.items():
        got = results[ident]
        label = f"{ident} Float{bits} {options}"
        assert got["bits"] == bits, label
        assert got["n_iter"] == n_iter, label
        assert got["warnings"] == warning_count, label
        np.testing.assert_array_equal(got["active"], active, err_msg=label)
        tol = 2e-4 if bits == 32 else 2e-10
        close(got["alphas"], alphas, tol, tol, f"{label} alphas")
        close(got["coefs"], coefs, tol, tol, f"{label} coefficients")


if __name__ == "__main__":
    source = "sklearn/linear_model/_least_angle.py"
    verify_reference([source])
    reference = load_pinned(source)
    pinned_code(reference.lars_path, source)
    pinned_code(reference.lars_path_gram, source)
    pinned_code(reference._lars_path_solver, source)
    binary = Path(sys.argv[1]).resolve()
    rng = np.random.RandomState(194)
    fixtures = []
    expected = {}
    for dtype in (np.float32, np.float64):
        for n, p in ((1, 1), (30, 6), (9, 5), (5, 9)):
            design = rng.normal(size=(n, p)).astype(dtype)
            target = rng.normal(size=n).astype(dtype)
            gram, xy = design.T @ design, design.T @ target
            for method, positive in (("lar", False), ("lasso", False), ("lasso", True)):
                for return_path in (True, False):
                    limits = [(0, 0), (2, 0), (12, 0.2), (12, 2)]
                    if n >= p:
                        limits.append((12, 0))
                    for max_iter, fraction in limits:
                        peak = max(xy) if positive else max(abs(xy))
                        options = dict(
                            method=method, positive=positive, max_iter=max_iter,
                            return_path=return_path, alpha_min=fraction * max(0, float(peak)) / n,
                        )
                        queue(gram, xy, n, **options)
                        for mode in (0, 1, -1):
                            queue(design, target, precompute=mode, **options)
        # Use an orthogonal wide design for a reproducible full-path endpoint.
        wide = np.eye(3, 7, dtype=dtype)
        target = np.array([6, -3, 1], dtype=dtype)
        for mode in (0, 1, -1):
            queue(wide, target, precompute=mode)
            queue(wide, target, precompute=mode, method="lasso")
        # The pinned bug-7778 fixture has repeated drops and re-entry.
        design = np.array([
            [0.47299829, 0, 0, 0, 0],
            [0.08239882, 0.85784863, 0, 0, 0],
            [0.30114139, -0.07501577, 0.80895216, 0, 0],
            [-0.01460346, -0.1015233, 0.0407278, 0.80338378, 0],
            [-0.69363927, 0.06754067, 0.18064514, -0.0803561, 0.40427291],
        ], dtype=dtype).T
        target = np.array([-6.45006793, -3.51251449, -8.52445396, 6.12277822, -19.42109366], dtype=dtype)
        for return_path in (True, False):
            queue(design.T @ design, design.T @ target, 5, method="lasso", return_path=return_path)
            queue(design, target, method="lasso", return_path=return_path)
            queue(np.zeros((2, 3), dtype=dtype), np.ones(2, dtype=dtype), return_path=return_path)
            queue(np.zeros((1, 1), dtype=dtype), np.ones(1, dtype=dtype), 2, return_path=return_path)
            queue(np.zeros((1, 1), dtype=dtype), np.ones(1, dtype=dtype), 2, return_path=return_path, eps=1e-3)
    check(binary)
    print(f"PASS: {len(fixtures)} dense design and Gram LARS path and endpoint cases against scikit-learn {REVISION}")
