"""Compare dense LassoLarsIC with the pinned scikit-learn implementation."""

from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import warnings

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from parity_io import FAMILY, REVISION, case_line, close, load_pinned, parse_results, pinned_code, verify_reference


def queue(
    X, y, *, criterion="aic", fit_intercept=True, precompute=-1, max_iter=500,
    positive=False, copy_X=True, variance=None, eps=np.finfo(float).eps, stable_prefix=None,
):
    bits = X.dtype.itemsize * 8
    weights = np.linspace(0.5, 1.5, len(X), dtype=X.dtype)
    arrays = {"X": X, "y": y, "weights": weights}
    gram = None
    if precompute == 2:
        prepared = X - X.mean(axis=0) if fit_intercept else X
        gram = prepared.T @ prepared
        arrays["gram"] = gram
    ident = str(len(fixtures))
    if stable_prefix is not None:
        stable_prefixes[ident] = stable_prefix
    fixtures.append(case_line(ident, bits, {
        "criterion": criterion, "fit_intercept": int(fit_intercept),
        "precompute": precompute, "max_iter": max_iter, "positive": int(positive),
        "copy_X": int(copy_X), "supplied_noise": int(variance is not None),
        "variance": variance if variance is not None else 0, "eps": eps,
    }, arrays))

    # Direct sklearn LARS can permute X in place, which also changes the
    # subsequent residuals evaluated by LassoLarsIC. Keep X in feature order.
    direct = precompute == 0 or (precompute == -1 and len(X) <= X.shape[1])
    model = reference.LassoLarsIC(
        criterion=criterion, fit_intercept=fit_intercept,
        precompute={-1: "auto", 0: False, 1: True, 2: gram}[precompute],
        max_iter=max_iter, positive=positive, copy_X=copy_X or direct,
        noise_variance=variance, eps=eps,
    )
    try:
        with warnings.catch_warnings(record=True) as diagnostics:
            warnings.simplefilter("always")
            model.fit(X.copy(), y.copy())
    except ValueError:
        expected[ident] = (bits, {"error": True})
        return

    prediction = model.predict(X)
    assert model.coef_.dtype == prediction.dtype == model.alphas_.dtype == X.dtype
    assert model.criterion_.dtype == np.float64
    expected[ident] = (bits, {
        "bits": bits, "coef": model.coef_, "intercept": np.atleast_1d(model.intercept_),
        "pred": prediction, "alphas": model.alphas_, "criterion": model.criterion_,
        "alpha": model.alpha_, "noise_variance": model.noise_variance_, "n_iter": model.n_iter_,
        "score": model.score(X, y, sample_weight=weights),
        "warnings": sum(issubclass(w.category, ConvergenceWarning) for w in diagnostics),
    })


def compare(binary):
    with NamedTemporaryFile(mode="w", dir=FAMILY / "builds") as cases:
        cases.write("\n".join(fixtures))
        cases.flush()
        results = parse_results(subprocess.check_output([binary, cases.name], text=True))
    assert results.keys() == expected.keys()
    maximum_prediction_error = {32: 0.0, 64: 0.0}
    rejections = 0
    for ident, (bits, want) in expected.items():
        got = results[ident]
        label = f"Float{bits} case {ident} {fixtures[int(ident)].split('|')[3]}"
        if "error" in want:
            assert "error" in got, label
            rejections += 1
            continue
        assert got.keys() == want.keys(), (label, got)
        tol = 2e-4 if bits == 32 else 2e-10
        stable_prefix = stable_prefixes.get(ident)
        for key, value in want.items():
            if key in ("bits", "n_iter", "warnings"):
                if stable_prefix is not None and key != "bits":
                    continue
                assert got[key] == value, (label, key, got[key], value)
            else:
                actual = got[key]
                if stable_prefix is not None and key in ("alphas", "criterion"):
                    assert len(actual) > stable_prefix
                    actual, value = actual[:stable_prefix], value[:stable_prefix]
                error = close(actual, value, tol, tol, f"{label} {key}")
                if key == "pred":
                    maximum_prediction_error[bits] = max(maximum_prediction_error[bits], error)
        assert len(got["alphas"]) == len(got["criterion"]) == got["n_iter"] + 1, label
        assert np.argmin(got["criterion"]) == np.argmin(want["criterion"]), label
    print(f"PASS: {len(fixtures) - rejections} LassoLarsIC fits and {rejections} rejections against {REVISION}")
    print(f"Maximum absolute prediction error: {maximum_prediction_error}")


if __name__ == "__main__":
    source = "sklearn/linear_model/_least_angle.py"
    base = "sklearn/linear_model/_base.py"
    verify_reference([source, base])
    load_pinned(base, register=True)
    reference = load_pinned(source)
    pinned_code(reference.LassoLarsIC.fit, source)
    pinned_code(reference.LassoLarsIC._estimate_noise_variance, source)
    pinned_code(reference.LinearRegression.fit, base)
    pinned_code(reference.lars_path, source)

    rng = np.random.RandomState(948)
    fixtures = []
    expected = {}
    stable_prefixes = {}
    diabetes_X, diabetes_y = load_diabetes(return_X_y=True)
    diabetes_X = np.column_stack([diabetes_X, rng.normal(size=(len(diabetes_X), 5))])
    diabetes_X = (diabetes_X - diabetes_X.mean(axis=0)) / diabetes_X.std(axis=0)
    for dtype in (np.float32, np.float64):
        for rows, features in ((23, 5), (6, 5), (5, 8)):
            X = (rng.normal(size=(rows, features)) + 1).astype(dtype)
            y = (X[:, 0] - 2 * X[:, 2] + rng.normal(scale=0.5, size=rows)).astype(dtype)
            # Limit the random wide path before its rank-deficient tail.
            # The orthogonal wide case below covers full-path fitting.
            limit = 3 if rows <= features else 500
            for criterion in ("aic", "bic"):
                for fit_intercept in (True, False):
                    for positive in (False, True):
                        for precompute in (-1, 0, 1, 2):
                            for variance in (None, 0.5):
                                queue(
                                    X, y, criterion=criterion, fit_intercept=fit_intercept,
                                    positive=positive, precompute=precompute, variance=variance,
                                    copy_X=not fit_intercept, max_iter=limit,
                                )
            queue(X, y[:, None], max_iter=2, variance=0.5)
            queue(X, y, max_iter=0, variance=0.5)
            queue(X, y, variance=0, max_iter=limit)
            if rows <= features and dtype == np.float32:
                # With a larger variance the selected knot precedes the
                # near-zero tail, whose length depends on backend rounding.
                queue(X, y, precompute=0, variance=3.0, stable_prefix=8)
        X = np.eye(5, 8, dtype=dtype)
        y = np.array([5, -3, 2, 1, 0], dtype=dtype)
        for precompute in (-1, 0, 1, 2):
            queue(X, y, fit_intercept=False, variance=0.5, precompute=precompute)
        X = np.eye(7, 3, dtype=dtype)
        y = np.zeros(7, dtype=dtype)
        queue(X, y)
        queue(X, y, fit_intercept=False, positive=True)
        queue(X, np.column_stack([y, y]), variance=1)
        queue(X, y, criterion="invalid")
        queue(X, y, variance=-1)
        queue(X, y, max_iter=-1)
        queue(X, y, eps=-1)
        queue(X, np.full_like(y, np.nan))
        for criterion in ("aic", "bic"):
            queue(diabetes_X.astype(dtype), diabetes_y.astype(dtype), criterion=criterion)
    compare(Path(sys.argv[1]).resolve())
