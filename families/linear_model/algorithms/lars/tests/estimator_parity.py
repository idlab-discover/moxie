"""Compare Lars and LassoLars with the pinned scikit-learn estimators."""

from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from parity_io import FAMILY, REVISION, case_line, close, load_pinned, parse_results, pinned_code, verify_reference


def queue(
    X, y, *, lasso, fit_intercept=True, fit_path=True, precompute=-1,
    limit=3, alpha=0.08, positive=False, eps=np.finfo(float).eps,
    jitter=None, supplied_xy=False, gram=None, copy_X=True,
):
    bits = X.dtype.itemsize * 8
    weights = np.linspace(0.5, 1.5, len(X), dtype=X.dtype)
    arrays = {"X": X, "y": y, "weights": weights}
    if precompute == 2:
        if gram is None:
            work = X - X.mean(axis=0) if fit_intercept else X
            gram = work.T @ work
        arrays["gram"] = gram
    if supplied_xy:
        work = X - X.mean(axis=0) if fit_intercept else X
        target = y - y.mean(axis=0) if fit_intercept else y
        arrays["xy"] = work.T @ target.reshape(len(y), -1)
    score = jitter is None or y.ndim == 1
    ident = str(len(fixtures))
    fixtures.append(case_line(ident, bits, {
        "lasso": int(lasso), "fit_intercept": int(fit_intercept), "fit_path": int(fit_path),
        "precompute": precompute, "limit": limit, "alpha": alpha, "positive": int(positive),
        "eps": eps, "jitter": int(jitter is not None), "jitter_amount": jitter or 0,
        "supplied_xy": int(supplied_xy), "copy_X": int(copy_X), "score": int(score),
    }, arrays))

    constructor = reference.LassoLars if lasso else reference.Lars
    specific = dict(alpha=alpha, max_iter=limit, positive=positive) if lasso else dict(n_nonzero_coefs=limit)
    # In direct multioutput mode the reference's in-place column swaps can
    # change the feature order seen by the next target. Compare against its
    # independent-column fits for the native read-only input contract.
    direct = precompute == 0 or (precompute == -1 and len(X) <= X.shape[1])
    oracle_copy = copy_X or (direct and y.ndim == 2)
    model = constructor(
        fit_intercept=fit_intercept, fit_path=fit_path,
        precompute={-1: "auto", 0: False, 1: True, 2: gram}[precompute],
        eps=eps, jitter=jitter, random_state=102, copy_X=oracle_copy, **specific,
    )
    try:
        with warnings.catch_warnings(record=True) as diagnostics:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X.copy(), y.copy(), Xy=arrays.get("xy"))
        pred = model.predict(X)
    except (ValueError, IndexError):
        expected[ident] = (bits, {"error": True})
        return

    counts = np.atleast_1d(model.n_iter_)
    assert model.coef_.dtype == pred.dtype == X.dtype
    record = {
        "bits": bits, "coef": model.coef_, "pred": pred,
        "intercept": np.broadcast_to(model.intercept_, (len(counts),)),
        "outputs": len(counts),
        "warnings": sum(issubclass(w.category, ConvergenceWarning) for w in diagnostics),
    }
    if score:
        record["score"] = model.score(X, y, sample_weight=weights)
    for index, count in enumerate(counts):
        record[f"n_iter_{index}"] = count
        record[f"alphas_{index}"] = model.alphas_ if len(counts) == 1 else model.alphas_[index]
        if fit_path:
            record[f"path_{index}"] = model.coef_path_ if len(counts) == 1 else model.coef_path_[index]
            record[f"active_{index}"] = model.active_ if len(counts) == 1 else model.active_[index]
    expected[ident] = (bits, record)


def compare(binary):
    work = FAMILY / "builds"
    work.mkdir(exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=work) as cases:
        cases.write("\n".join(fixtures))
        cases.flush()
        results = parse_results(subprocess.check_output([binary, cases.name], text=True))
    assert results.keys() == expected.keys()
    max_prediction_error = {32: 0.0, 64: 0.0}
    rejected = 0
    for ident, (bits, want) in expected.items():
        got = results[ident]
        label = f"Float{bits} case {ident} {fixtures[int(ident)].split('|')[3]}"
        if "error" in want:
            assert "error" in got, label
            rejected += 1
            continue
        assert got.keys() == want.keys(), (label, got)
        tol = 2e-4 if bits == 32 else 2e-10
        for key, value in want.items():
            if key in ("bits", "outputs", "warnings") or key.startswith(("active_", "n_iter_")):
                np.testing.assert_array_equal(got[key], value, err_msg=label + " " + key)
            else:
                want_value = value if key == "score" else np.atleast_1d(value)
                error = close(got[key], want_value, tol, tol, f"{label} {key}")
                if key == "pred":
                    max_prediction_error[bits] = max(max_prediction_error[bits], error)
    print(f"PASS: {len(fixtures) - rejected} least-angle estimator fits and {rejected} rejections against {REVISION}")
    print(f"Maximum absolute prediction error: {max_prediction_error}")


if __name__ == "__main__":
    source = "sklearn/linear_model/_least_angle.py"
    base = "sklearn/linear_model/_base.py"
    verify_reference([source, base])
    load_pinned(base, register=True)
    reference = load_pinned(source)
    pinned_code(reference.Lars.fit, source)
    pinned_code(reference.Lars._fit, source)
    pinned_code(reference.LassoLars.__init__, source)
    pinned_code(reference._preprocess_data, base)
    rng = np.random.RandomState(112)
    fixtures = []
    expected = {}
    for dtype in (np.float32, np.float64):
        for rows, features in ((24, 5), (6, 9)):
            X = (rng.normal(size=(rows, features)) + 2).astype(dtype)
            y = (rng.normal(size=(rows, 2)) + 5).astype(dtype)
            for lasso, positive in ((False, False), (True, False), (True, True)):
                for fit_path in (True, False):
                    for fit_intercept in (True, False):
                        for precompute in (-1, 0, 1, 2):
                            for target in (y[:, 0], y[:, :1], y):
                                queue(
                                    X, target, lasso=lasso, positive=positive, fit_path=fit_path,
                                    fit_intercept=fit_intercept, precompute=precompute,
                                    supplied_xy=precompute == 2, copy_X=not fit_intercept,
                                )
                queue(X, y[:, 0], lasso=lasso, positive=positive, jitter=0.25, limit=2)
                queue(X, y, lasso=lasso, positive=positive, jitter=0.25)
                queue(X, y[:, 0], lasso=lasso, positive=positive, eps=0)
                queue(X, y[:, 0], lasso=lasso, positive=positive, limit=-1)
            queue(X, y[:, 0], lasso=True, limit=0)
            queue(X, y[:, 0], lasso=True, alpha=-1)
            queue(X, y[:, 0], lasso=True, eps=-1)
            queue(X, y[:, 0], lasso=False, precompute=2, gram=np.eye(features + 1, dtype=dtype))
            queue(X, y[:, 0], lasso=False, jitter=-1)
        X = rng.normal(size=(9, 3)).astype(dtype)
        target = rng.normal(size=(9, 1)).astype(dtype)
        queue(X, target, lasso=False, jitter=0.25, limit=2)
        queue(X, np.full(9, np.nan, dtype=dtype), lasso=True)
    compare(Path(sys.argv[1]).resolve())
