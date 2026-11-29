"""Compare dense multi-task estimators against pinned Python and Cython."""
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

FAMILY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(FAMILY / "tools"))

from childcheck import environment
from parity_io import REVISION, case_line, close, parse_results, pinned_code
from pinned_coordinate import load

SOURCE = "sklearn/linear_model/_coordinate_descent.py"
OUTPUT = FAMILY / "builds/multitask"


def main():
    reference, _ = load(
        FAMILY / "algorithms/multitask", initialize_multitask_workspace=True,
    )
    pinned_code(reference.MultiTaskElasticNet.fit, SOURCE)
    pinned_code(reference.MultiTaskLasso.__init__, SOURCE)
    pinned_code(reference.enet_path, SOURCE)
    rng = np.random.default_rng(8281)
    fixtures = []
    expected = {}
    expected_paths = {}
    rejected = set()

    def add(bits, cls, params, X, y, weights=None, refit=None, reject=False):
        label = f"multitask-{len(fixtures)}"
        encoded = dict(
            lasso=int(cls is reference.MultiTaskLasso),
            alpha=params["alpha"],
            ratio=params.get("l1_ratio", 1),
            intercept=int(params["fit_intercept"]),
            max_iter=params["max_iter"],
            tol=params["tol"],
            random=int(params["selection"] == "random"),
            seed=params["random_state"],
        )
        arrays = dict(X=X, y=y)
        if weights is not None:
            if np.ndim(weights):
                arrays["weights"] = weights
            else:
                encoded["scalar_weight"] = weights
        if refit is not None:
            encoded["refit"] = refit
        fixtures.append(case_line(label, bits, encoded, arrays))
        model = cls(**params, warm_start=refit is not None)
        with warnings.catch_warnings(record=True) as diagnostics:
            warnings.simplefilter("always", ConvergenceWarning)
            try:
                model.fit(X, y, sample_weight=weights)
            except ValueError:
                assert reject, (label, params)
                rejected.add(label)
                return
            assert not reject, (label, params)
            if refit is not None:
                diagnostics.clear()
                model.set_params(alpha=refit).fit(X, y)
        assert model.coef_.dtype == X.dtype
        prediction = model.predict(X)
        assert prediction.dtype == X.dtype
        expected[label] = (
            bits, params,
            dict(coef=model.coef_, intercept=np.broadcast_to(model.intercept_, (y.shape[1],)),
                 pred=prediction, gap=model.dual_gap_, eps=model.eps_, score=model.score(X, y)),
            model.n_iter_, not any(issubclass(w.category, ConvergenceWarning) for w in diagnostics),
        )

    def add_path(bits, X, y, ratio, mode):
        label = f"multitask-path-{len(fixtures)}"
        params = dict(
            path=1, ratio=ratio, n_alphas=6, max_iter=2 if mode == "capped" else 1000,
            random=int(mode in ("random", "capped")), positive=int(mode == "positive"),
            early_stopping=int(mode != "forced"),
        )
        arrays = dict(X=X, y=y)
        if mode in ("explicit", "capped"):
            arrays["alphas"] = np.array([0.1, 0.8, 0.1, 0.3], dtype=np.float64)
            arrays["initial"] = np.full((y.shape[1], X.shape[1]), 0.1, dtype=X.dtype)
        if mode in ("weighted", "weighted-gram"):
            weights = np.linspace(0.0, 2.0, len(X), dtype=X.dtype)
            arrays["sw"] = weights
            scale = len(X) / weights.sum(dtype=np.float64)
            root = np.sqrt((weights.astype(np.float64) * scale).astype(X.dtype))
            X, y = X * root[:, None], y * root[:, None]
        if mode in ("gram", "weighted-gram"):
            arrays["gram"] = X.T @ X
            arrays["cross"] = X.T @ y
        fixtures.append(case_line(label, bits, params, arrays))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            try:
                result = reference.enet_path(
                    X, y, l1_ratio=ratio, alphas=arrays.get("alphas", params["n_alphas"]),
                    coef_init=arrays["initial"].copy() if "initial" in arrays else None,
                    precompute=arrays.get("gram", False), Xy=arrays.get("cross"),
                    positive=bool(params["positive"]), max_iter=params["max_iter"], tol=1e-5,
                    early_stopping=bool(params["early_stopping"]), random_state=24,
                    selection="random" if params["random"] else "cyclic", return_n_iter=True,
                )
            except ValueError:
                assert mode == "positive" or ratio == 0 and mode == "generated"
                rejected.add(label)
                return
        assert result[1].dtype == X.dtype
        gap_scale = float(np.sum(y.astype(np.float64) ** 2) / len(y))
        expected_paths[label] = (bits, mode, params["max_iter"], gap_scale, result)

    for dtype in (np.float32, np.float64):
        bits = np.dtype(dtype).itemsize * 8
        for n_rows, features, tasks in ((31, 7, 3), (11, 16, 4), (6, 1, 2), (9, 5, 1)):
            X = rng.normal(size=(n_rows, features)).astype(dtype)
            if features > 1:
                X[:, -1] = 0
            W = rng.normal(size=(features, tasks))
            W[1::2] = 0
            y = (X @ W + rng.normal(scale=0.2, size=(n_rows, tasks)) + 3).astype(dtype)
            weights = rng.uniform(0.1, 2, n_rows).astype(dtype)
            weights[0] = 0
            for mode in ("generated", "explicit", "random", "capped", "gram", "forced", "positive"):
                add_path(bits, X, y, 0.6, mode)
            add_path(bits, X, y, 0.6, "weighted")
            add_path(bits, X, y, 1.0, "weighted-gram")
            add_path(bits, X, np.zeros_like(y), 1.0, "generated")
            add_path(bits, X, y, 0.0, "explicit")
            add_path(bits, X, y, 0.0, "generated")
            for cls, ratio in (
                (reference.MultiTaskLasso, None),
                (reference.MultiTaskElasticNet, 0.35),
                (reference.MultiTaskElasticNet, 0.0),
            ):
                for mode in ("plain", "weighted", "scalar", "random", "random-limit",
                             "no-intercept", "warm", "zero-target", "zero-design",
                             "large-alpha", "ols"):
                    params = dict(
                        alpha=100.0 if mode == "large-alpha" else 0.0 if mode == "ols" else 0.14,
                        max_iter=2 if mode == "random-limit" else 1000,
                        fit_intercept=mode != "no-intercept",
                        tol=1e-5, selection="random" if mode in ("random", "random-limit") else "cyclic",
                        random_state=24,
                    )
                    if ratio is not None:
                        params["l1_ratio"] = ratio
                    add(
                        bits, cls, params, np.zeros_like(X) if mode == "zero-design" else X,
                        np.zeros_like(y) if mode == "zero-target" else y,
                        weights=weights if mode == "weighted" else 3.0 if mode == "scalar" else None,
                        refit=0.04 if mode == "warm" else None,
                    )
        base = dict(alpha=0.2, fit_intercept=True, max_iter=1000, tol=1e-5,
                    selection="cyclic", random_state=24, l1_ratio=0.5)
        for design, targets, updates in (
            (X, y[:, 0], {}), (X, y[:-1], {}), (X[:, 0], y, {}),
            (np.full_like(X, np.inf), y, {}), (X, np.full_like(y, np.nan), {}),
            (X, y, dict(alpha=-1)), (X, y, dict(tol=-1)), (X, y, dict(max_iter=0)),
            (X, y, dict(l1_ratio=1.1)), (X, y, dict(random_state=-1)),
        ):
            add(bits, reference.MultiTaskElasticNet, dict(base, **updates), design, targets, reject=True)
        for weights in (np.full(len(y), np.nan, dtype=dtype), np.ones(len(y) - 1, dtype=dtype)):
            add(bits, reference.MultiTaskElasticNet, base, X, y, weights=weights, reject=True)

    fixture_path = OUTPUT / "fixtures.txt"
    fixture_path.write_text("\n".join(fixtures) + "\n")
    process = subprocess.run(
        [OUTPUT / "parity_driver", fixture_path], env=environment(FAMILY),
        text=True, capture_output=True, check=True,
    )
    results = parse_results(process.stdout)
    assert results.keys() == expected.keys() | expected_paths.keys() | rejected
    worst = {32: {}, 64: {}}
    iteration_differences = {32: 0, 64: 0}
    for label, (bits, params, oracle, n_iter, converged) in expected.items():
        result = results[label]
        assert "error" not in result, (label, result)
        tolerance = 3e-5 if bits == 32 else 2e-10
        for key, value in oracle.items():
            error = close(result[key], value, tolerance, tolerance, f"{label} {bits} {params} {key}")
            worst[bits][key] = max(worst[bits].get(key, 0), error)
        assert bool(result["converged"]) == converged, (label, params, result, oracle)
        assert 0 <= result["n_iter"] <= params["max_iter"]
        if n_iter == 0 or params["max_iter"] == 2:
            assert result["n_iter"] == n_iter, (label, params, result["n_iter"], n_iter)
        iteration_differences[bits] += result["n_iter"] != n_iter

    for label in rejected:
        assert results[label].get("error", "").startswith("ValueError"), (label, results[label])
    path_errors = {32: {}, 64: {}}
    for label, (bits, mode, max_iter, gap_scale, oracle) in expected_paths.items():
        result = results[label]
        assert "error" not in result, (label, result)
        tolerance = 3e-5 if bits == 32 else 2e-10
        shape = tuple(int(result[key]) for key in ("tasks", "features", "candidates"))
        result["coefs"] = result["coefs"].reshape(shape)
        for key, value in zip(("alphas", "coefs", "gaps"), oracle[:3], strict=True):
            atol = tolerance
            if bits == 32 and key == "gaps" and mode in ("weighted", "weighted-gram"):
                # Different reduction order can stop on adjacent sweeps.
                atol += 1e-5 * gap_scale
            error = close(result[key], value, tolerance, atol, f"{label} {mode} {key}")
            path_errors[bits][key] = max(path_errors[bits].get(key, 0), error)
        counts = result["iterations"]
        assert counts.shape == np.shape(oracle[3])
        assert np.all((0 <= counts) & (counts <= max_iter))
        if mode == "forced":
            assert np.all(counts >= 1)
        if mode == "capped" or not np.any(oracle[3]):
            np.testing.assert_array_equal(counts, oracle[3], err_msg=label)
    print(f"PASS: {len(expected)} multi-task fits, {len(expected_paths)} paths and {len(rejected)} rejections against sklearn {REVISION}")
    for bits, errors in worst.items():
        print(f"Float{bits}: max absolute errors {errors}; differing n_iter_ in {iteration_differences[bits]} fits")
        print(f"Float{bits} paths: max absolute errors {path_errors[bits]}")


if __name__ == "__main__":
    main()
