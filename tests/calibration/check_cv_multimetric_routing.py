# SPDX-License-Identifier: BSD-3-Clause
"""Compare independently routed calibration scorers with pinned scikit-learn."""

from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.utils import _metadata_requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io

calibration_path = "sklearn/calibration.py"
bayes_path = "sklearn/naive_bayes.py"
split_path = "sklearn/model_selection/_split.py"
selection_path = "sklearn/model_selection/_validation.py"
search_path = "sklearn/model_selection/_search.py"
scorer_path = "sklearn/metrics/_scorer.py"
classification_path = "sklearn/metrics/_classification.py"
validation_path = "sklearn/utils/validation.py"
routing_path = "sklearn/utils/_metadata_requests.py"
io.verify_reference([
    calibration_path, bayes_path, split_path, selection_path, search_path, scorer_path,
    classification_path, validation_path, routing_path,
])
assert Path(_metadata_requests.__file__).read_bytes() == (io.REFERENCE / routing_path).read_bytes()

split = io.load_pinned(split_path, register=True)
scorer = io.load_pinned(scorer_path, register=True)
selection = io.load_pinned(selection_path, register=True)
search = io.load_pinned(search_path)
validation = io.load_pinned(validation_path)
selection._check_method_params = validation._check_method_params
search._check_method_params = validation._check_method_params
calibration = io.load_pinned(calibration_path)
calibration._check_method_params = validation._check_method_params
gaussian_nb = io.load_pinned(bayes_path).GaussianNB
accuracy = io.load_pinned(classification_path).accuracy_score
io.pinned_code(selection.cross_validate, selection_path)
io.pinned_code(search.GridSearchCV.fit, search_path)
io.pinned_code(search.RandomizedSearchCV.fit, search_path)
io.pinned_code(search.GridSearchCV.score, search_path)
assert search._fit_and_score is selection._fit_and_score
io.pinned_code(scorer.make_scorer, scorer_path)
io.pinned_code(accuracy, classification_path)
io.pinned_code(calibration.CalibratedClassifierCV.fit, calibration_path)
io.pinned_code(gaussian_nb.fit, bayes_path)

rows = np.arange(30)
labels = rows % 3
X = np.column_stack((2 * labels + rows % 7, rows % 5 - labels))
weights = {
    "sample_weight": 1.0 + (rows * 5) % 11,
    "training_weight": 1.0 + (rows * 2) % 7,
    "first_weight": 1.0 + (rows * 7) % 13,
}
names = ["first", "second", "plain"]
expected = []

with config_context(enable_metadata_routing=True):
    base = gaussian_nb().set_fit_request(sample_weight="training_weight")
    model = calibration.CalibratedClassifierCV(base, cv=2)
    model.set_fit_request(sample_weight=True).set_score_request(sample_weight="estimator_score_only")
    scorers = {
        name: scorer.make_scorer(accuracy).set_score_request(sample_weight=request)
        for name, request in zip(names, ("first_weight", "training_weight", False))
    }
    for case, (features, target) in enumerate((
        (X.astype(np.float64), 5 * labels - 7),
        (X.astype(np.float32), (1 << 54) + labels),
        (X.astype(np.float32), labels.astype(str)),
    )):
        for cv in (split.KFold(3, shuffle=True, random_state=17), None):
            result = selection.cross_validate(
                model, features, target, scoring=scorers, cv=cv, params=weights,
                return_train_score=True, error_score="raise",
            )
            train, test = (
                np.column_stack([result[f"{kind}_{name}"] for name in names]).ravel()
                for kind in ("train", "test")
            )
            # Separate aliases must produce observably different weighted scores.
            assert np.any(test[::3] != test[1::3])
            expected.extend(zip(train, test))
        if case == 0:
            grid = search.GridSearchCV(
                model, {"method": ["sigmoid"]}, scoring=scorers,
                refit="first", error_score="raise",
            ).fit(features, target, **weights)
            random = search.RandomizedSearchCV(
                model, {"method": ["sigmoid"]}, scoring=scorers,
                n_iter=1, random_state=17, refit="second", error_score="raise",
            ).fit(features, target, **weights)
            np.testing.assert_equal(
                grid.score(features, target), scorers["first"](grid.best_estimator_, features, target),
            )
            np.testing.assert_equal(
                random.score(features, target), scorers["second"](random.best_estimator_, features, target),
            )
            # Pinned search selects the refit scorer but passes its alias through
            # as an unexpected keyword. Compare weighted results with that
            # scorer on the pinned search's refitted estimator.
            with np.testing.assert_raises_regex(TypeError, "first_weight"):
                grid.score(features, target, first_weight=weights["first_weight"])
            with np.testing.assert_raises_regex(TypeError, "training_weight"):
                random.score(features, target, training_weight=weights["training_weight"])
            first = scorers["first"](
                grid.best_estimator_, features, target, sample_weight=weights["first_weight"],
            )
            second = scorers["second"](
                random.best_estimator_, features, target, sample_weight=weights["training_weight"],
            )
            assert first != second
            expected.append((first, second))
            with np.testing.assert_raises_regex(TypeError, "sample_weight"):
                grid.score(features, target, sample_weight=weights["sample_weight"])
            with np.testing.assert_raises(ValueError):
                scorers["first"](grid.best_estimator_, features, target, sample_weight=weights["first_weight"][:1])

    with np.testing.assert_raises_regex(TypeError, "estimator_score_only"):
        selection.cross_validate(
            model, X, labels, scoring=scorers,
            params={**weights, "estimator_score_only": weights["first_weight"]},
            error_score="raise",
        )
    scorers["plain"] = scorer.make_scorer(accuracy).set_score_request(sample_weight=None)
    with np.testing.assert_raises(UnsetMetadataPassedError):
        selection.cross_validate(model, X, labels, scoring=scorers, params=weights, error_score="raise")

observed = np.loadtxt(subprocess.check_output([sys.argv[1]], text=True).splitlines())
np.testing.assert_allclose(observed, expected, atol=2e-15, rtol=0)
print(
    f"PASS routed multimetric calibration: {observed.size - 2} train/test and 2 refit scores, "
    f"max absolute error {np.max(np.abs(observed - expected)):.3g}"
)
