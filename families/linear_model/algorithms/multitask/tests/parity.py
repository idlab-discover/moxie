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
    rng = np.random.default_rng(8281)
    fixtures = []
    expected = {}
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
    assert results.keys() == expected.keys() | rejected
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
    print(f"PASS: {len(expected)} multi-task fits and {len(rejected)} rejections against sklearn {REVISION}")
    for bits, errors in worst.items():
        print(f"Float{bits}: max absolute errors {errors}; differing n_iter_ in {iteration_differences[bits]} fits")


if __name__ == "__main__":
    main()
