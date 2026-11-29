# SPDX-License-Identifier: BSD-3-Clause
"""Compare routed calibration in model selection with pinned scikit-learn."""

from io import StringIO
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from sklearn import config_context
from sklearn.exceptions import DataConversionWarning, UnsetMetadataPassedError
from sklearn.utils import _metadata_requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io

calibration_path = "sklearn/calibration.py"
bayes_path = "sklearn/naive_bayes.py"
split_path = "sklearn/model_selection/_split.py"
selection_path = "sklearn/model_selection/_validation.py"
search_path = "sklearn/model_selection/_search.py"
validation_path = "sklearn/utils/validation.py"
routing_path = "sklearn/utils/_metadata_requests.py"
io.verify_reference([
    calibration_path, bayes_path, split_path, selection_path, search_path,
    validation_path, routing_path,
])
assert Path(_metadata_requests.__file__).read_bytes() == (io.REFERENCE / routing_path).read_bytes()

split = io.load_pinned(split_path, register=True)
selection = io.load_pinned(selection_path, register=True)
search = io.load_pinned(search_path)
validation = io.load_pinned(validation_path)
selection._check_method_params = validation._check_method_params
search._check_method_params = validation._check_method_params
calibration = io.load_pinned(calibration_path)
calibration._check_method_params = validation._check_method_params
gaussian_nb = io.load_pinned(bayes_path).GaussianNB
io.pinned_code(selection.cross_val_predict, selection_path)
io.pinned_code(selection.cross_val_score, selection_path)
io.pinned_code(selection.validation_curve, selection_path)
io.pinned_code(selection.learning_curve, selection_path)
io.pinned_code(search.GridSearchCV.fit, search_path)
io.pinned_code(search.RandomizedSearchCV.fit, search_path)
io.pinned_code(search.GridSearchCV.score, search_path)
assert search._fit_and_score is selection._fit_and_score
io.pinned_code(calibration.CalibratedClassifierCV.fit, calibration_path)
io.pinned_code(gaussian_nb.fit, bayes_path)
assert selection.check_cv is split.check_cv

# The oracle accepts single columns and warns while flattening them.
warnings.filterwarnings("ignore", message="A column-vector y was passed", category=DataConversionWarning)

rows = np.arange(30)
labels = rows % 3
X = np.column_stack((2 * labels + rows % 7, rows % 5 - labels)).astype(np.float64)
y = 5 * labels - 7
calibration_weights = 1.0 + (rows * 5) % 11
training_weights = 1.0 + (rows * 2) % 7
scoring_weights = 1.0 + (rows * 7) % 13
lines = subprocess.check_output([sys.argv[1]], text=True).splitlines()


def check_search_scores(offset, name, fitted_search, X, y):
    expected = np.array([
        [fitted_search.cv_results_[f"split{fold}_{kind}_score"][candidate]
         for kind in ("train", "test")]
        for candidate in range(len(fitted_search.cv_results_["params"]))
        for fold in range(fitted_search.n_splits_)
    ])
    observed = np.loadtxt(StringIO("\n".join(lines[offset : offset + len(expected)])))
    np.testing.assert_allclose(observed, expected, atol=2e-15, rtol=0)
    best, score = lines[offset + len(expected)].split()
    assert int(best) == fitted_search.best_index_
    np.testing.assert_allclose(
        float(score), fitted_search.score(X, y, scoring_weight=scoring_weights), atol=2e-15, rtol=0,
    )
    try:
        fitted_search.score(X, y, training_weight=training_weights)
    except TypeError as err:
        assert "training_weight" in str(err)
    else:
        raise AssertionError("search.score accepted a fit-only alias")
    error = np.max(np.abs(observed - expected))
    print(f"PASS routed {name}: {expected.size} fold scores, max error {error:.3g}, and weighted refit score")
    return offset + len(expected) + 1


def check_search(offset, name, model, X, y, params, *, randomized=False):
    methods = ["sigmoid", "isotonic"]
    grid = search.GridSearchCV(
        model, {"method": methods, "cv": [2, 3]},
        return_train_score=True, error_score="raise",
    ).fit(X, y, **params)
    offset = check_search_scores(offset, f"{name} grid search", grid, X, y)
    if randomized:
        random_search = search.RandomizedSearchCV(
            model, {"method": ["isotonic"], "cv": [3]}, n_iter=1, random_state=13,
            return_train_score=True, error_score="raise",
        ).fit(X, y, **params)
        offset = check_search_scores(offset, f"{name} randomized search", random_search, X, y)
    return check_curves(offset, name, model, X, y, params, methods)


def check_curves(offset, name, model, X, y, params, methods):
    shuffled_cv = split.KFold(3, shuffle=True, random_state=17)
    default = selection.validation_curve(
        model, X, y, param_name="method", param_range=methods,
        params=params, error_score="raise",
    )
    shuffled = selection.validation_curve(
        model, X, y, param_name="method", param_range=methods,
        cv=shuffled_cv, params=params, error_score="raise",
    )
    expected = np.column_stack([
        np.concatenate((default_scores, shuffled_scores), axis=1).ravel()
        for default_scores, shuffled_scores in zip(default, shuffled)
    ])
    observed = np.loadtxt(StringIO("\n".join(lines[offset : offset + len(expected)])))
    np.testing.assert_allclose(observed, expected, atol=2e-15, rtol=0)
    offset += len(expected)
    validation_error = np.max(np.abs(observed - expected))

    folds = list(split.StratifiedKFold().split(X, y))
    learning_kwargs = {"train_sizes": [0.5, 1.0], "params": params, "error_score": "raise"}
    sizes, train, test = selection.learning_curve(model, X, y, cv=folds, **learning_kwargs)
    shuffled_sizes, shuffled_train, shuffled_test = selection.learning_curve(
        model, X, y, cv=shuffled_cv, shuffle=True, random_state=31, **learning_kwargs,
    )
    learning_error = 0.0
    for i in range(len(sizes)):
        assert [int(size) for size in lines[offset].split()] == [sizes[i], shuffled_sizes[i]]
        offset += 1
        expected = np.column_stack((
            np.concatenate((train[i], shuffled_train[i])),
            np.concatenate((test[i], shuffled_test[i])),
        ))
        observed = np.loadtxt(StringIO("\n".join(lines[offset : offset + len(expected)])))
        np.testing.assert_allclose(observed, expected, atol=2e-15, rtol=0)
        offset += len(expected)
        learning_error = max(learning_error, np.max(np.abs(observed - expected)))
    print(
        f"PASS routed curves ({name}): validation max error {validation_error:.3g}, "
        f"learning max error {learning_error:.3g}, and exact training sizes"
    )
    return offset


native = np.loadtxt(StringIO("\n".join(lines[: len(rows)])))
score_count = 5
offset = len(rows)
native_scores = np.asarray(lines[offset : offset + score_count], dtype=np.float64)
offset += score_count
column_y = y.astype(np.float64)[:, None]

with config_context(enable_metadata_routing=True):
    base = gaussian_nb().set_fit_request(sample_weight="training_weight")
    model = calibration.CalibratedClassifierCV(base, cv=2)
    model.set_fit_request(sample_weight=True).set_score_request(sample_weight="scoring_weight")
    params = {"sample_weight": calibration_weights, "training_weight": training_weights}
    scoring_params = {**params, "scoring_weight": scoring_weights}
    for column, name, kwargs in (
        (0, "routed default folds", {"params": params}),
        (1, "unweighted default folds", {}),
        (2, "routed shuffled folds", {
            "params": params, "cv": split.KFold(3, shuffle=True, random_state=17),
        }),
    ):
        expected = selection.cross_val_predict(model, X, column_y, **kwargs)
        np.testing.assert_array_equal(native[:, column], expected)
        print(f"PASS Float64 column, {name}: {len(expected)} out-of-fold predictions")

    expected_scores = selection.cross_val_score(
        model, X, column_y, params={**params, "scoring_weight": scoring_weights},
        error_score="raise",
    )
    np.testing.assert_allclose(native_scores, expected_scores, atol=2e-15, rtol=0)
    error = np.max(np.abs(native_scores - expected_scores))
    print(f"PASS routed fit and score: {len(expected_scores)} outer fold scores, max error {error:.3g}")
    offset = check_search(offset, "Float64 column", model, X, column_y, scoring_params, randomized=True)
    with np.testing.assert_raises_regex(TypeError, "unknown_weight"):
        selection.validation_curve(
            model, X, y, param_name="method", param_range=["isotonic"],
            params={**scoring_params, "unknown_weight": scoring_weights},
        )
    unset = model.set_fit_request(sample_weight=None)
    with np.testing.assert_raises_regex(UnsetMetadataPassedError, "sample_weight"):
        selection.learning_curve(unset, X, y, params=scoring_params)
    model.set_fit_request(sample_weight=True)
    print("PASS curve requests reject unknown and unset keys")

assert np.any(native[:, 0] != native[:, 1]), "routing must change at least one prediction"

native_strings = np.array([line.split() for line in lines[offset : offset + len(rows)]])
offset += len(rows)
native_string_scores = np.asarray(lines[offset : offset + score_count], dtype=np.float64)
offset += score_count
string_y = np.array(["éland", "ant", "yak"])[labels]
string_column = string_y[:, None]
with config_context(enable_metadata_routing=True):
    for column, cv_kwargs in (
        (0, {}),
        (1, {"cv": split.StratifiedKFold(3, shuffle=True, random_state=17)}),
    ):
        expected = selection.cross_val_predict(model, X, string_column, params=params, **cv_kwargs)
        np.testing.assert_array_equal(native_strings[:, column], expected)
        print(f"PASS routed string column ({column + 1}/2): {len(expected)} predictions")

    unweighted = selection.cross_val_predict(model, X, string_y)
    assert np.any(native_strings[:, 0] != unweighted), "routing must change a string prediction"
    with np.testing.assert_raises_regex(TypeError, "scoring_weight"):
        selection.cross_val_predict(model, X, string_y, params=scoring_params)
    unset = calibration.CalibratedClassifierCV(
        gaussian_nb().set_fit_request(sample_weight="training_weight"), cv=2,
    )
    unset.set_fit_request(sample_weight=None)
    with np.testing.assert_raises_regex(UnsetMetadataPassedError, "sample_weight"):
        selection.cross_val_predict(unset, X, string_y, params=params)
    print("PASS string prediction fit requests reject score-only and unset keys")

    expected = selection.cross_val_score(
        model, X, string_column, params={**params, "scoring_weight": scoring_weights},
        error_score="raise",
    )
    np.testing.assert_allclose(native_string_scores, expected, atol=2e-15, rtol=0)
    error = np.max(np.abs(native_string_scores - expected))
    print(f"PASS routed string fit and score: {len(expected)} scores, max error {error:.3g}")
    offset = check_search(offset, "string column", model, X, string_column, scoring_params)

integer_y = (1 << 54) + labels
with config_context(enable_metadata_routing=True):
    for name, numeric_y in (
        ("Int64 column", integer_y[:, None]),
        ("Int List", integer_y.tolist()),
        ("Float32 column", column_y.astype(np.float32)),
        ("Float64 column", column_y),
    ):
        # Parse integer predictions directly as int64 to preserve values above 2**53.
        dtype = np.asarray(numeric_y).dtype
        predicted = np.loadtxt(StringIO("\n".join(lines[offset : offset + len(rows)])), dtype=dtype)
        offset += len(rows)
        scores = np.asarray(lines[offset : offset + score_count], dtype=np.float64)
        offset += score_count
        for column, cv_kwargs in (
            (0, {}),
            (1, {"cv": split.StratifiedKFold(3, shuffle=True, random_state=17)}),
        ):
            expected = selection.cross_val_predict(model, X, numeric_y, params=params, **cv_kwargs)
            np.testing.assert_array_equal(predicted[:, column], expected)
        expected = selection.cross_val_score(
            model, X, numeric_y, params={**params, "scoring_weight": scoring_weights},
            error_score="raise",
        )
        np.testing.assert_allclose(scores, expected, atol=2e-15, rtol=0)
        error = np.max(np.abs(scores - expected))
        print(f"PASS routed {name}: {predicted.size} predictions, {len(scores)} scores, max score error {error:.3g}")
        if name == "Int64 column":
            offset = check_search(offset, name, model, X, numeric_y, scoring_params)
float_X = X.astype(np.float32)
with config_context(enable_metadata_routing=True):
    for name, target, dtype, splits, search_enabled in (
        ("Float64 labels", y.astype(np.float64), np.float64, (
            {"params": params},
            {},
            {"params": params, "cv": split.KFold(3, shuffle=True, random_state=17)},
        ), True),
        ("string labels", string_y, str, (
            {"params": params},
            {"params": params, "cv": split.StratifiedKFold(3, shuffle=True, random_state=17)},
        ), True),
        ("Int64 array labels", integer_y, np.int64, (
            {"params": params},
            {"params": params, "cv": split.StratifiedKFold(3, shuffle=True, random_state=17)},
        ), True),
        ("Int List labels", integer_y.tolist(), np.int64, (
            {"params": params},
            {"params": params, "cv": split.StratifiedKFold(3, shuffle=True, random_state=17)},
        ), False),
    ):
        predictions = np.loadtxt(
            StringIO("\n".join(lines[offset : offset + len(rows)])), dtype=dtype,
        )
        offset += len(rows)
        for column, kwargs in enumerate(splits):
            expected = selection.cross_val_predict(model, float_X, target, **kwargs)
            np.testing.assert_array_equal(predictions[:, column], expected)
        expected_scores = selection.cross_val_score(
            model, float_X, target, params=scoring_params, error_score="raise",
        )
        observed_scores = np.asarray(lines[offset : offset + score_count], dtype=np.float64)
        offset += score_count
        np.testing.assert_allclose(observed_scores, expected_scores, atol=2e-15, rtol=0)
        error = np.max(np.abs(observed_scores - expected_scores))
        print(
            f"PASS Float32 features with {name}: {predictions.size} predictions, "
            f"{score_count} scores, max score error {error:.3g}"
        )
        if search_enabled:
            offset = check_search(
                offset, f"Float32 features, {name}", model, float_X, target,
                scoring_params, randomized=dtype is np.float64,
            )
assert offset == len(lines)
