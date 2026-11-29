"""Gram OMP against the pinned sklearn public function."""
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np

FAMILY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(FAMILY / "tools"))
from parity_io import REVISION, case_line, close, load_pinned, parse_results, pinned_code, verify_reference

SOURCE = "sklearn/linear_model/_omp.py"
OUTPUT = FAMILY / "builds/omp"


def compare():
    print("scikit-learn source SHA256", verify_reference([SOURCE]))
    oracle = load_pinned(SOURCE).orthogonal_mp_gram
    pinned_code(oracle, SOURCE)
    rng = np.random.default_rng(108)
    fixtures = []
    expected = {}
    rejected = []

    for dtype in (np.float32, np.float64):
        bits = np.dtype(dtype).itemsize * 8
        for rows, columns, targets in ((24, 13, 1), (8, 15, 3), (8, 8, 2)):
            X = rng.normal(size=(rows, columns)).astype(dtype)
            y = rng.normal(size=(rows, targets)).astype(dtype)
            gram = X.T @ X
            xy = X.T @ y
            norms = np.sum(y**2, axis=0)
            for n_targets in dict.fromkeys((1, targets)):
                cov = xy[:, 0] if n_targets == 1 else xy
                for count, tol in ((None, None), (3, None), (1, 0.85 * float(norms[0])),
                                   (None, 0.25 * float(norms[0]))):
                    if count is None and tol is None and columns < 10:
                        continue
                    params = {}
                    arrays = {"gram": gram, "cov": cov}
                    if count is not None:
                        params["count"] = count
                    if tol is not None:
                        params["tol"] = tol
                        arrays["norms"] = norms[:n_targets]
                    for path in (False, True):
                        label = str(len(fixtures))
                        fixtures.append(case_line(label, bits, dict(params, path=int(path)), arrays))
                        expected[label] = (bits, arrays, count, tol, path)

        identity = np.eye(3, dtype=dtype)
        for name, gram, cov in (
            ("tie-after-swap", identity, np.array([1, -1, 2], dtype=dtype)),
            ("zero", identity, np.zeros(3, dtype=dtype)),
            ("dependent", np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=dtype),
             np.array([2, 2, 1], dtype=dtype)),
            ("different-lengths", identity, np.array([[2, 3], [0, -2], [0, 1]], dtype=dtype)),
            ("singleton", np.ones((1, 1), dtype=dtype), np.array([-5], dtype=dtype)),
        ):
            label = f"{bits}-{name}"
            count = len(gram)
            arrays = dict(gram=gram, cov=cov)
            fixtures.append(case_line(label, bits, dict(count=count, path=1), arrays))
            expected[label] = (bits, arrays, count, None, True)

        for name, squared_norm in (("exact", 9), ("unreachable", 10)):
            label = f"{bits}-zero-tol-{name}"
            arrays = dict(gram=identity, cov=np.array([0, 3, 0], dtype=dtype),
                          norms=np.array([squared_norm], dtype=dtype))
            fixtures.append(case_line(label, bits, dict(tol=0, path=1), arrays))
            expected[label] = (bits, arrays, None, 0, True)

        cov = np.ones(3, dtype=dtype)
        for params, arrays in (
            ({}, dict(gram=identity, cov=cov)),
            ({"count": 4}, dict(gram=identity, cov=cov)),
            ({"count": 0}, dict(gram=identity, cov=cov)),
            ({"tol": -1}, dict(gram=identity, cov=cov, norms=[3])),
            ({"tol": 1}, dict(gram=identity, cov=cov)),
            ({"tol": 1}, dict(gram=identity, cov=cov, norms=[-1])),
            ({"tol": 1}, dict(gram=identity, cov=cov, norms=[1, 2])),
            ({"count": 1}, dict(gram=identity[:2], cov=cov)),
            ({"count": 1}, dict(gram=identity, cov=cov[:2])),
        ):
            label = f"reject-{len(rejected)}"
            rejected.append(label)
            fixtures.append(case_line(label, bits, dict(params, path=0), arrays))

    data = OUTPUT / "fixtures.txt"
    data.write_text("\n".join(fixtures) + "\n")
    got = parse_results(subprocess.check_output([OUTPUT / "parity_driver", data], text=True))
    assert set(got) == set(expected) | set(rejected)
    worst = {32: 0.0, 64: 0.0}
    for label, (bits, arrays, count, tol, path) in expected.items():
        gram, cov = arrays["gram"], arrays["cov"]
        n_features = len(gram)
        n_targets = 1 if cov.ndim == 1 else cov.shape[1]
        tolerance = 2e-5 if bits == 32 else 2e-12
        actual = got[label]
        assert "error" not in actual, (label, actual)
        norms = arrays.get("norms")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            coefficients, steps = oracle(
                gram, cov, n_nonzero_coefs=count, tol=tol,
                norms_squared=None if norms is None else (np.asarray(norms[0]) if cov.ndim == 1 else norms),
                return_n_iter=True,
            )
        assert coefficients.dtype == gram.dtype
        both = np.asarray(coefficients).reshape(
            (n_features,) if n_targets == 1 else (n_features, n_targets)
        )
        worst[bits] = max(worst[bits], close(actual["coef"], both, tolerance, tolerance, label))
        for target, step in enumerate(np.atleast_1d(steps)):
            assert actual[f"steps{target}"] == step, (label, target, actual, step)
            # Compare each target independently because sklearn's combined path
            # truncates the shared step axis when another target stops early.
            with warnings.catch_warnings(record=True) as diagnostics:
                warnings.simplefilter("always")
                reference = oracle(
                    gram, cov if cov.ndim == 1 else cov[:, target],
                    n_nonzero_coefs=count, tol=tol,
                    norms_squared=None if norms is None else np.asarray(norms[target]),
                    return_path=path,
                )
            premature = any("ended prematurely" in str(w.message) for w in diagnostics)
            assert actual[f"premature{target}"] == premature, (label, target, actual)
            if path:
                assert actual[f"path_steps{target}"] == step
                if step:
                    want = np.asarray(reference).reshape(n_features, step)
                    err = close(actual[f"path{target}"], want, tolerance, tolerance, label)
                    worst[bits] = max(worst[bits], err)
            else:
                assert f"path_steps{target}" not in actual
    for label in rejected:
        assert got[label].get("error", "").startswith("ValueError:"), (label, got[label])
    print(f"PASS: {len(expected)} Gram OMP cases against {REVISION} and {len(rejected)} native input rejections")
    print(f"Maximum absolute coefficient or path error by dtype: {worst}")


if __name__ == "__main__":
    compare()
