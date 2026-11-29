"""Compare dense LarsCV and LassoLarsCV with pinned scikit-learn."""

from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import warnings

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, TimeSeriesSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from parity_io import FAMILY, REVISION, case_line, close, load_pinned, parse_results, pinned_code, verify_reference


def queue(
    X, y, *, lasso=False, fit_intercept=True, precompute=-1, max_iter=500,
    positive=False, copy_X=True, eps=np.finfo(float).eps, splits=0,
    shuffle=False, time_series=False, max_n_alphas=1000, n_jobs=1, field_tolerances=None,
):
    bits = X.dtype.itemsize * 8
    weights = np.linspace(0.5, 1.5, len(X), dtype=X.dtype)
    arrays = {"X": X, "y": y, "weights": weights}
    gram = None
    if precompute == 2:
        centered = X - X.mean(axis=0) if fit_intercept else X
        gram = centered.T @ centered
        arrays["gram"] = gram
    ident = str(len(fixtures))
    if field_tolerances:
        fixture_tolerances[ident] = field_tolerances
    fixtures.append(case_line(ident, bits, {
        "lasso": int(lasso), "fit_intercept": int(fit_intercept),
        "precompute": precompute, "max_iter": max_iter, "positive": int(positive),
        "copy_X": int(copy_X), "eps": eps, "splits": splits, "shuffle": int(shuffle),
        "time_series": int(time_series), "max_n_alphas": max_n_alphas, "n_jobs": n_jobs,
    }, arrays))
    cv = splits or None
    if shuffle:
        cv = KFold(splits, shuffle=True, random_state=23)
    if time_series:
        cv = TimeSeriesSplit(n_splits=splits)
    cls = reference.LassoLarsCV if lasso else reference.LarsCV
    extra = {"positive": positive} if lasso else {}
    model = cls(
        cv=cv, fit_intercept=fit_intercept, max_iter=max_iter, max_n_alphas=max_n_alphas,
        precompute={-1: "auto", 0: False, 1: True, 2: gram}[precompute],
        copy_X=copy_X, eps=eps, n_jobs=0 if n_jobs == 0 else 1, **extra,
    )
    try:
        with warnings.catch_warnings(record=True) as diagnostics:
            warnings.simplefilter("always")
            model.fit(X.copy(), y.copy())
    except ValueError:
        expected[ident] = (bits, {"error": True})
        return

    prediction = model.predict(X)
    assert prediction.dtype == model.coef_.dtype == model.cv_alphas_.dtype == X.dtype
    assert model.mse_path_.dtype == np.float64
    expected[ident] = (bits, {
        "bits": bits, "coef": model.coef_, "intercept": np.atleast_1d(model.intercept_),
        "pred": prediction, "alphas": model.alphas_, "cv_alphas": model.cv_alphas_,
        "mse_path": model.mse_path_, "coef_path": model.coef_path_, "active": model.active_,
        "alpha": model.alpha_, "n_iter": model.n_iter_,
        "score": model.score(X, y, sample_weight=weights),
        "warnings": sum(w.category is UserWarning for w in diagnostics),
    })


def compare(binary):
    with NamedTemporaryFile(mode="w", dir=FAMILY / "builds") as cases:
        cases.write("\n".join(fixtures))
        cases.flush()
        results = parse_results(subprocess.check_output([binary, cases.name], text=True))
    assert results.keys() == expected.keys()
    max_prediction_error = {32: 0.0, 64: 0.0}
    rejections = 0
    for ident, (bits, want) in expected.items():
        got = results[ident]
        label = f"Float{bits} case {ident} {fixtures[int(ident)].split('|')[3]}"
        if "error" in want:
            assert "error" in got, (label, got)
            rejections += 1
            continue
        assert got.keys() == want.keys(), (label, got)
        tol = 2e-4 if bits == 32 else 2e-10
        for key, value in want.items():
            if key in ("bits", "n_iter", "active", "warnings"):
                np.testing.assert_array_equal(got[key], value, err_msg=f"{label} {key}")
            else:
                field_tol = fixture_tolerances.get(ident, {}).get(key, tol)
                error = close(got[key], value, field_tol, field_tol, f"{label} {key}")
                if key == "pred":
                    max_prediction_error[bits] = max(max_prediction_error[bits], error)
        assert np.argmin(got["mse_path"].mean(axis=1)) == np.argmin(want["mse_path"].mean(axis=1)), label
    print(f"PASS: {len(fixtures) - rejections} LARS CV fits and {rejections} rejections against {REVISION}")
    print(f"Maximum absolute prediction error: {max_prediction_error}")


if __name__ == "__main__":
    source = "sklearn/linear_model/_least_angle.py"
    base = "sklearn/linear_model/_base.py"
    verify_reference([source, base])
    load_pinned(base, register=True)
    reference = load_pinned(source)
    pinned_code(reference.LarsCV.fit, source)
    pinned_code(reference.Lars._fit, source)
    pinned_code(reference._lars_path_residues, source)

    rng = np.random.RandomState(1845)
    fixtures = []
    expected = {}
    fixture_tolerances = {}
    diabetes_X, diabetes_y = load_diabetes(return_X_y=True)
    diabetes_X = diabetes_X / diabetes_X.std(axis=0)
    for dtype in (np.float32, np.float64):
        X = (rng.normal(size=(29, 5)) + 2).astype(dtype)
        y = (X[:, 0] - 1.25 * X[:, 2] + rng.normal(scale=0.8, size=len(X))).astype(dtype)
        for lasso in (False, True):
            for fit_intercept in (False, True):
                for precompute in (-1, 0, 1, 2):
                    for limit in (2, 500):
                        queue(
                            X, y, lasso=lasso, fit_intercept=fit_intercept,
                            precompute=precompute, max_iter=limit, copy_X=fit_intercept,
                        )
            queue(X, y[:, None], lasso=lasso, splits=4, shuffle=True, n_jobs=2, max_n_alphas=6)
            queue(X, y, lasso=lasso, splits=3, time_series=True, n_jobs=-1, max_iter=2)
            queue(X, y, lasso=lasso, splits=4, max_iter=0, max_n_alphas=2)
            queue(X, y, lasso=lasso, eps=0)
            queue(X, y, lasso=lasso, max_n_alphas=0)
            queue(X, y, lasso=lasso, max_iter=-1)
            queue(X, y, lasso=lasso, n_jobs=0)
            queue(X, y, lasso=lasso, splits=30)
            queue(X, np.column_stack([y, y]), lasso=lasso)
            queue(X, np.zeros_like(y), lasso=lasso)
            queue(X, np.full_like(y, np.nan), lasso=lasso)
            # The original diabetes features have near-dependent columns.
            # Float32 path rounding is amplified by the lowest-alpha folds.
            field_tolerances = None
            if dtype == np.float32:
                field_tolerances = {"coef_path": 4e-4} if lasso else {"mse_path": 3e-3}
            queue(
                diabetes_X.astype(dtype), diabetes_y.astype(dtype), lasso=lasso,
                n_jobs=2, field_tolerances=field_tolerances,
            )
        queue(X, y, lasso=True, positive=True, n_jobs=2, max_n_alphas=7)
        queue(X, y, lasso=True, positive=True, precompute=0, splits=4)
        wide = rng.normal(size=(9, 13)).astype(dtype)
        wide_y = (wide[:, 1] - 2 * wide[:, 0] + rng.normal(size=len(wide))).astype(dtype)
        for lasso in (False, True):
            queue(wide, wide_y, lasso=lasso, splits=3, max_iter=3)
        one = rng.normal(size=(7, 1)).astype(dtype)
        queue(one, one[:, 0] + 1, lasso=True, splits=7)
    compare(Path(sys.argv[1]).resolve())
