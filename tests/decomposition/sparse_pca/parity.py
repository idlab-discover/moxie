"""Compare restored dense SparsePCA estimators against pinned scikit-learn."""

from pathlib import Path
import sys
import warnings
from unittest.mock import patch

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils import _array_api

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from oracle import ROOT, REVISION, assert_close, load_pinned, run_native

sys.path.insert(0, str(ROOT.parent / "linear_model/tools"))
from pinned_coordinate import load as load_coordinate


def compare(reference, dtype, name, x, held, *, online=False, count=3, alpha=0.4,
            ridge_alpha=0.01, method="lars", max_iter=4, tol=0,
            warm=None, batch_size=3, shuffle=False, patience=None):
    x, held = x.astype(dtype), held.astype(dtype)
    callback = []

    def report(state):
        callback.append((state["i"], state["batch_cost"]))

    options = dict(alpha=alpha, ridge_alpha=ridge_alpha, method=method,
                   max_iter=max_iter, tol=tol, random_state=12)
    if online:
        model = reference.MiniBatchSparsePCA(1).set_params(
            n_components=count, batch_size=batch_size, shuffle=shuffle, callback=report,
            max_no_improvement=patience, **options,
        )
    else:
        model = reference.SparsePCA(1).set_params(
            n_components=count, **options, **(dict(U_init=warm[0].astype(dtype),
                                    V_init=warm[1].astype(dtype)) if warm else {}),
        )
    def reference_matrix(code, rows):
        if rows == 1:
            # The pinned ridge solver squeezes a single target.
            assert code.shape == (model.n_components_,), name
            return code.reshape(1, -1)
        assert code.shape == (rows, model.n_components_), name
        return code

    train_code = reference_matrix(model.fit_transform(x), x.shape[0])
    code = reference_matrix(model.transform(held), held.shape[0])
    inverse = model.inverse_transform(code)
    expected = dict(train=train_code, fit_transform=train_code, held=code, inverse=inverse,
                    components=model.components_, mean=model.mean_)
    got = run_native(
        ROOT / "builds/sparse_pca_driver", dtype, [x, held, *(warm or (x[:1], x[:1]))],
        "online" if online else "batch", count if count is not None else "none",
        alpha, ridge_alpha, method, max_iter, tol, batch_size, int(shuffle),
        patience if patience is not None else "none", int(warm is not None),
    )
    context = f"{dtype.__name__} {name}"
    tol = 3e-4 if dtype == np.float32 else 2e-7
    # Batch initialization pads an overcomplete SVD with NumPy's default
    # Float64 zeros. Native storage keeps the selected dtype throughout.
    promoted = dtype == np.float32 and not online and count is not None and count > min(x.shape)
    for key, value in expected.items():
        expected_dtype = np.float64 if promoted and key != "mean" else dtype
        assert value.dtype == expected_dtype, (context, key, value.dtype)
        assert_close(got.get(key), value, tol, f"{context} {key}")
    if not online:
        assert_close(got.get("error"), model.error_, tol, f"{context} error")
    for key in ("n_iter", "n_components", "n_features_in"):
        assert_close(got.get(key.removesuffix("_in")), getattr(model, key + "_"),
                     0, f"{context} {key}")
    names = model.get_feature_names_out()
    assert [got[f"name{i}"] for i in range(len(names))] == list(names), context
    assert list(got.get("callback_step", [])) == [i for i, _ in callback], context
    assert_close(got.get("callback_cost"), [cost for _, cost in callback],
                 tol, f"{context} callback costs")


def main():
    reference = load_pinned("sklearn/decomposition/_sparse_pca.py")
    dictionary = load_pinned("sklearn/decomposition/_dict_learning.py")
    with patch.object(_array_api, "array_device", lambda array: None, create=True):
        extmath = load_pinned("sklearn/utils/extmath.py")
        reference.svd_flip = extmath.svd_flip
        dictionary._randomized_svd = extmath._randomized_svd
    least_angle = load_pinned("sklearn/linear_model/_least_angle.py")
    dictionary.LassoLars = least_angle.LassoLars
    dictionary.Lasso = load_coordinate(ROOT)[0].Lasso
    reference.MiniBatchDictionaryLearning = dictionary.MiniBatchDictionaryLearning
    reference.dict_learning = dictionary.dict_learning
    reference.ridge_regression = load_pinned("sklearn/linear_model/_ridge.py").ridge_regression

    rng = np.random.RandomState(43)
    x = rng.normal(size=(9, 6)) + np.arange(6) / 2
    held = rng.normal(size=(4, 6))
    warm = rng.normal(size=(9, 3)), rng.normal(size=(3, 6))
    zero_rows = np.zeros_like(x) + np.arange(6)
    cases = [
        ("batch-lars", x, held, {}),
        ("batch-cd", x, held, dict(method="cd")),
        ("batch-converged", x, held, dict(tol=0.02, max_iter=30)),
        ("batch-inferred-count", x, held, dict(count=None)),
        ("batch-overcomplete", x, held, dict(count=8, ridge_alpha=0.3)),
        ("batch-warm", x, held, dict(warm=warm)),
        ("batch-warm-zero-iterations", x, held, dict(warm=warm, max_iter=0)),
        ("batch-unregularized", x, held, dict(warm=warm, max_iter=0, ridge_alpha=0)),
        ("batch-all-zero-loadings", zero_rows, held, dict(ridge_alpha=0)),
        ("batch-single-feature", x[:, :1], held[:1, :1], dict(count=1)),
        ("batch-single-sample", x[:1], held, dict(count=2)),
        ("batch-single-cell", x[:1, :1], held[:1, :1], dict(count=1)),
        ("online-lars", x, held, dict(online=True)),
        ("online-cd", x, held, dict(online=True, method="cd")),
        ("online-shuffled", x, held, dict(online=True, shuffle=True)),
        ("online-inferred-count", x, held, dict(online=True, count=None)),
        ("online-overcomplete", x[:5], held, dict(online=True, count=8, ridge_alpha=0.3)),
        ("online-no-improvement", x, held, dict(online=True, patience=0, max_iter=30)),
        ("online-dictionary-tolerance", x, held, dict(online=True, tol=10, max_iter=30)),
        ("online-all-zero-loadings", zero_rows, held, dict(online=True, ridge_alpha=0)),
        ("online-zero-epochs", x, held, dict(online=True, max_iter=0)),
        ("online-single-sample", x[:1], held, dict(online=True, count=2)),
        ("online-single-cell", x[:1, :1], held[:1, :1], dict(online=True, count=1)),
    ]
    with warnings.catch_warnings():
        # Deliberately exercise coefficient and early-stopping edges.
        warnings.simplefilter("ignore", ConvergenceWarning)
        for dtype in (np.float32, np.float64):
            for name, train, test, options in cases:
                compare(reference, dtype, name, train, test, **options)
    print(f"PASS: {2 * len(cases)} SparsePCA and MiniBatchSparsePCA cases against local sklearn {REVISION}")


if __name__ == "__main__":
    main()
