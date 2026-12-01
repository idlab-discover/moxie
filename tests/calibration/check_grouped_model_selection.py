# SPDX-License-Identifier: BSD-3-Clause
"""Compare nested, grouped calibration CV with the pinned sklearn reference."""

from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io

split_path = "sklearn/model_selection/_split.py"
selection_path = "sklearn/model_selection/_validation.py"
search_path = "sklearn/model_selection/_search.py"
calibration_path = "sklearn/calibration.py"
nb_path = "sklearn/naive_bayes.py"
validation_path = "sklearn/utils/validation.py"
io.verify_reference([
    split_path, selection_path, search_path, calibration_path, nb_path, validation_path,
    "sklearn/utils/_metadata_requests.py",
])

split = io.load_pinned(split_path, register=True)
selection = io.load_pinned(selection_path, register=True)
search = io.load_pinned(search_path)
calibration = io.load_pinned(calibration_path)
validation = io.load_pinned(validation_path)
selection._check_method_params = validation._check_method_params
search._check_method_params = validation._check_method_params
calibration._check_method_params = validation._check_method_params
gaussian_nb = io.load_pinned(nb_path).GaussianNB
assert search._fit_and_score is selection._fit_and_score
io.pinned_code(search.GridSearchCV.fit, search_path)
io.pinned_code(search.RandomizedSearchCV.fit, search_path)
io.pinned_code(selection.validation_curve, selection_path)
io.pinned_code(selection.learning_curve, selection_path)
io.pinned_code(selection.cross_validate, selection_path)
io.pinned_code(selection.cross_val_predict, selection_path)
io.pinned_code(calibration.CalibratedClassifierCV.fit, calibration_path)
io.pinned_code(gaussian_nb.fit, nb_path)
io.pinned_code(split.GroupKFold._iter_test_indices, split_path)
io.pinned_code(split.StratifiedKFold._make_test_folds, split_path)

rows = np.arange(36)
label = rows % 2
X = np.column_stack((((rows * 17) % 29 + 5 * label) / 8, ((rows * 11) % 19 + 3 * label) / 4))
mode = sys.argv[2] if len(sys.argv) == 3 else "float"
if mode == "numeric":
    y = 2**53 + label
    parse_label = int
elif mode == "uint64":
    y = np.uint64(2**63 + 4096) + label.astype(np.uint64)
    parse_label = int
elif mode == "string":
    y = np.where(label == 0, "ant", "zebra")
    parse_label = str
else:
    assert mode == "float"
    y = 5 * label - 2
    parse_label = float
params = {
    "outer_groups": rows // 4,
    "inner_groups": 2**53 + (rows // 4 + rows % 4) % 9,
    "calibration_weight": 1.0 + rows % 5,
    "train_weight": 1.0 + rows % 7,
}


def model_and_splitter():
    model = calibration.CalibratedClassifierCV(
        gaussian_nb().set_fit_request(sample_weight="train_weight"),
        cv=split.GroupKFold(2).set_split_request(groups="inner_groups"),
    ).set_fit_request(sample_weight="calibration_weight")
    model.set_score_request(sample_weight="score_weight")
    outer = split.GroupKFold(3).set_split_request(groups="outer_groups")
    return model, outer


def reference_outputs(features):
    with config_context(enable_metadata_routing=True):
        model, outer = model_and_splitter()
        result = selection.cross_validate(
            model, features, y, cv=outer,
            params={**params, "score_weight": 1.0 + rows % 11},
            return_estimator=True, return_indices=True, error_score="raise",
        )
        labels = selection.cross_val_predict(model, features, y, cv=outer, params=params)
    indices = result["indices"]["test"]
    probabilities = np.concatenate([
        estimator.predict_proba(features[test])
        for estimator, test in zip(result["estimator"], indices, strict=True)
    ])
    return result["test_score"], np.concatenate(indices), labels, probabilities


records = [line.split() for line in subprocess.check_output(sys.argv[1:], text=True).splitlines()]
actual_scores = [float(fields[1]) for fields in records if fields[0] == "score"]
actual_rows = [fields[1:] for fields in records if fields[0] == "row"]
indices = [int(row[0]) for row in actual_rows]
actual_labels = [parse_label(row[1]) for row in actual_rows]
actual_probabilities = np.array([row[2:] for row in actual_rows], dtype=float)


def compare(features, label, atol, rtol):
    scores, test_indices, labels, probabilities = reference_outputs(features)
    np.testing.assert_allclose(actual_scores, scores, atol=2e-15, rtol=0)
    np.testing.assert_array_equal(indices, test_indices)
    assert actual_labels == labels[indices].tolist()
    np.testing.assert_allclose(actual_probabilities, probabilities, atol=atol, rtol=rtol)
    error = np.max(np.abs(actual_probabilities - probabilities))
    print(
        f"PASS nested grouped CV ({label}): {len(scores)} weighted fold scores, "
        f"{len(test_indices)} labels, {probabilities.size} probabilities "
        f"(max absolute error {error:.3g})"
    )


# Calibration widens Float32 features before fitting; every fixture value is
# exactly representable in both dtypes. Sklearn's Float32 GaussianNB response
# and sigmoid path differ from its Float64 path on these folds.
compare(X, mode, atol=1e-7, rtol=1e-7)
if mode == "string":
    compare(X.astype(np.float32), "string, Float32 reference", atol=6e-5, rtol=0)
if mode in ("numeric", "uint64"):
    expected = [
        (fold, row)
        for fold, (_, test) in enumerate(split.StratifiedKFold().split(X, y))
        for row in test
    ]
    actual = [tuple(map(int, fields[1:])) for fields in records if fields[0] == "stratified"]
    np.testing.assert_array_equal(actual, expected)
    print(f"PASS default stratified splits ({mode}): all {len(expected)} test indices")


def observed(tag):
    return np.array([fields[1:] for fields in records if fields[0] == tag], dtype=float)


def compare_search_and_curves():
    methods = ["sigmoid", "isotonic"]
    score_weights = {"score_weight": 1.0 + rows % 11}
    routed = {**params, **score_weights}
    with config_context(enable_metadata_routing=True):
        model, outer = model_and_splitter()
        grid = search.GridSearchCV(
            model, {"method": methods}, cv=outer, return_train_score=True, error_score="raise",
        ).fit(X, y, **routed)
        random = search.RandomizedSearchCV(
            model, {"method": ["isotonic"]}, n_iter=1, random_state=13, cv=outer,
            return_train_score=True, error_score="raise",
        ).fit(X, y, **routed)
        for tag, fitted in [("grid", grid), ("random", random)]:
            expected = [
                [fitted.cv_results_[f"split{fold}_{kind}_score"][candidate]
                 for kind in ("train", "test")]
                for candidate in range(len(fitted.cv_results_["params"]))
                for fold in range(fitted.n_splits_)
            ]
            np.testing.assert_allclose(observed(tag), expected, atol=2e-15, rtol=0)
            result_tag = "best" if tag == "grid" else "random_best"
            np.testing.assert_allclose(
                observed(result_tag), [[fitted.best_index_, fitted.score(X, y, **score_weights)]],
                atol=2e-15, rtol=0,
            )
        refit = grid.predict_proba(X)
        np.testing.assert_allclose(observed("refit"), refit, atol=1e-7, rtol=1e-7)

        train, test = selection.validation_curve(
            model, X, y, param_name="method", param_range=methods, cv=outer,
            params=routed, error_score="raise",
        )
        np.testing.assert_allclose(
            observed("validation"), np.column_stack((train.ravel(), test.ravel())), atol=2e-15, rtol=0,
        )
        sizes, train, test = selection.learning_curve(
            model, X, y, train_sizes=[0.5, 1.0], cv=outer, params=routed, error_score="raise",
        )
        np.testing.assert_array_equal(observed("size").ravel(), sizes)
        np.testing.assert_allclose(
            observed("learning"), np.column_stack((train.ravel(), test.ravel())), atol=2e-15, rtol=0,
        )

    error = np.max(np.abs(observed("refit") - refit))
    print(f"PASS grouped search and curves ({mode}): 42 weighted fold scores, both best indices "
          f"and weighted refit scores, 2 training sizes, and {refit.size} refit probabilities "
          f"(max absolute error {error:.3g})")


compare_search_and_curves()
