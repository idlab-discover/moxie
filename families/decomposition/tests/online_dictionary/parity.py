"""Compare online dictionary updates, transforms, callbacks and stopping with sklearn."""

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


def compare(reference, dtype, name, x, held, initial, *, mode="fit", count=3,
            alpha=0.36, method="lars", transform="omp", epochs=4, batch=3,
            shuffle=False, tol=0, patience=None, split=False, positive_code=False,
            positive_dict=False, solver_iter=1000):
    callback = []

    def report(state):
        callback.append((state["i"], state["batch_cost"]))

    x, held = x.astype(dtype), held.astype(dtype)
    # Earlier sklearn CD passes a Float64 coefficient view for zero-padded
    # one-sample systems. Use its supported dtype for those oracle cases.
    oracle_dtype = np.float64 if method == "cd" and solver_iter == 8 else dtype
    train, test = x.astype(oracle_dtype), held.astype(oracle_dtype)
    warm = None if initial is None else initial.astype(oracle_dtype)
    common = dict(alpha=alpha, max_iter=epochs, dict_init=warm, callback=report,
                  batch_size=batch, shuffle=shuffle, random_state=12, tol=tol,
                  max_no_improvement=patience, positive_code=positive_code,
                  positive_dict=positive_dict)
    if mode in ("function", "dictionary_only"):
        result = reference.dict_learning_online(
            train, count, return_code=mode == "function", method=method,
            method_max_iter=solver_iter, **common,
        )
        if mode == "function":
            code, dictionary = result
            expected = {"components": dictionary, "train_code": code}
        else:
            expected = {"components": result}
    else:
        model = reference.MiniBatchDictionaryLearning(
            count, fit_algorithm=method, transform_algorithm=transform,
            transform_alpha=0.23, split_sign=split, transform_max_iter=solver_iter, **common,
        )
        expected = {}
        if mode == "partial":
            model.partial_fit(train).partial_fit(test).partial_fit(train)
        elif mode == "fit_partial":
            model.fit(train).partial_fit(test)
        else:
            expected["train_code"] = model.fit_transform(train)
        code = model.transform(test)
        expected.update(components=model.components_, n_steps=model.n_steps_,
                        n_iter=getattr(model, "n_iter_", 0), n_features=model.n_features_in_,
                        held_code=code, inverse=model.inverse_transform(code))

    got = run_native(
        ROOT / "builds/online_dictionary_driver", dtype,
        [x, held, initial if initial is not None else x[:1]],
        mode, count if count is not None else "none", alpha, method, transform, epochs, batch,
        int(shuffle), tol, patience if patience is not None else "none",
        int(split), int(positive_code), int(positive_dict), solver_iter, int(initial is not None),
    )
    context = f"{dtype.__name__} {name}"
    limit = 1.5e-4 if dtype == np.float32 else 2e-7
    for key, value in expected.items():
        assert_close(got.get(key), value, 0 if key.startswith("n_") else limit, f"{context} {key}")
    if mode == "dictionary_only":
        assert "train_code" not in got, context
    if mode not in ("function", "dictionary_only"):
        names = model.get_feature_names_out()
        assert [got[f"name{i}"] for i in range(len(names))] == list(names), context
    assert list(got.get("callback_step", [])) == [i for i, _ in callback], context
    assert_close(got.get("callback_cost"), [cost for _, cost in callback], limit, f"{context} callback cost")


def main():
    reference = load_pinned("sklearn/decomposition/_dict_learning.py")
    # Bridge a renamed device helper in the support wheel. The oracle is NumPy-only.
    with patch.object(_array_api, "array_device", lambda array: None, create=True):
        reference._randomized_svd = load_pinned("sklearn/utils/extmath.py")._randomized_svd
    reference.Lasso = load_coordinate(ROOT)[0].Lasso
    least_angle = load_pinned("sklearn/linear_model/_least_angle.py")
    reference.LassoLars, reference.Lars = least_angle.LassoLars, least_angle.Lars
    reference.orthogonal_mp_gram = load_pinned("sklearn/linear_model/_omp.py").orthogonal_mp_gram

    rng = np.random.RandomState(27)
    x, held, initial = rng.normal(size=(8, 5)), rng.normal(size=(4, 5)), rng.normal(size=(3, 5))
    cases = [
        ("default-code", {}),
        ("shuffle-with-randomized-init", dict(shuffle=True)),
        ("overcomplete-wide", dict(count=7, batch=2, shuffle=True, epochs=2)),
        ("zero-data", dict(count=3, batch=2, epochs=2)),
        ("inferred-count", dict(count=None, epochs=2)),
        ("truncate-init", dict(count=2, shuffle=True)),
        ("pad-init", dict(count=5, alpha=50, shuffle=True)),
        ("zero-epochs", dict(epochs=0)),
        ("zero-solver-steps", dict(mode="function", method="cd", solver_iter=0)),
        ("zero-solver-steps-transform", dict(method="cd", transform="lasso_cd", solver_iter=0)),
        ("batch-exceeds-row-count", dict(batch=100)),
        ("tol", dict(epochs=10, tol=10)),
        ("no-improvement", dict(alpha=50, epochs=9, patience=2)),
        ("zero-patience", dict(epochs=8, patience=0)),
        ("split-code", dict(split=True, transform="lasso_lars")),
        ("threshold", dict(transform="threshold")),
        ("lars-transform", dict(transform="lars")),
        ("partial", dict(mode="partial", batch=2, shuffle=True)),
        ("partial-with-atom-resampling", dict(mode="partial", count=5, alpha=50, transform="threshold")),
        ("fit-then-partial", dict(mode="fit_partial", shuffle=True, epochs=2)),
        ("zero-epochs-then-partial", dict(mode="fit_partial", shuffle=True, epochs=0)),
        ("function", dict(mode="function", shuffle=True)),
        ("dictionary-only", dict(mode="dictionary_only", shuffle=True)),
        ("positive-cd", dict(method="cd", transform="lasso_cd", batch=4,
                             positive_code=True, positive_dict=True, shuffle=True, epochs=3)),
        ("cd-remainder", dict(method="cd", transform="lasso_cd", batch=7, epochs=2)),
    ]
    singleton_cases = [
        ("single-sample-function", x[:1], held, dict(mode="function", count=2)),
        ("single-sample-fit", x[:1], held, dict(count=2)),
        ("single-sample-split-transform", x, held[:1],
         dict(split=True, transform="lasso_lars")),
        ("single-sample-partial", x[:1], held[:1], dict(mode="partial", count=2)),
        ("single-sample-resumed-update", x, held[:1], dict(mode="fit_partial")),
        ("single-feature", x[:, :1], held[:1, :1], dict(count=1)),
    ]
    checked = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for dtype in (np.float32, np.float64):
            for name, options in cases:
                train = x[:3] if name == "overcomplete-wide" else x
                if name == "zero-data":
                    train = np.zeros((4, x.shape[1]))
                init = None if name in ("shuffle-with-randomized-init", "overcomplete-wide", "inferred-count", "zero-data") else initial
                if name == "cd-remainder" and dtype == np.float32:
                    options = dict(options, solver_iter=8)
                compare(reference, dtype, name, train, held, init, **options)
                checked += 1
            for name, train, test, options in singleton_cases:
                compare(reference, dtype, name, train, test, None, **options)
                checked += 1
    print(f"PASS: {checked} online dictionary cases (including restored estimators) against local sklearn {REVISION}")


if __name__ == "__main__":
    main()
