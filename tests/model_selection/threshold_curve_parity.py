"""Compare native fold scoring with the pinned sklearn curve scorer."""

from collections import defaultdict
from pathlib import Path
import subprocess
import sys

import numpy as np
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, balanced_accuracy_score, make_scorer
from sklearn.metrics._scorer import _CurveScorer
from sklearn.model_selection import TunedThresholdClassifierCV
from sklearn.utils._response import _get_response_values_binary

ROOT = Path(__file__).resolve().parents[2]
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


class Responses(ClassifierMixin, BaseEstimator):
    def __init__(self, classes, values):
        self.classes = classes
        self.classes_ = np.asarray(classes)
        self.values = values

    def predict_proba(self, X):
        return self.values

    def decision_function(self, X):
        return self.values

    def fit(self, X, y):
        return self


def weighted_balanced_accuracy(y, predictions, *, pos_label, sample_weight):
    return balanced_accuracy_score(y, predictions, sample_weight=sample_weight)


def accuracy(y, predictions, *, pos_label):
    return accuracy_score(y, predictions)


def main(executable):
    for module in (
        "sklearn/metrics/_scorer.py",
        "sklearn/metrics/_classification.py",
        "sklearn/model_selection/_classification_threshold.py",
        "sklearn/utils/_response.py",
    ):
        reference = subprocess.check_output(
            ["git", "-C", ROOT.parent / "scikit-learn", "show", f"{REVISION}:{module}"]
        )
        assert (Path(sklearn.__file__).parent.parent / module).read_bytes() == reference

    actual = defaultdict(list)
    for line in subprocess.check_output([executable], text=True).splitlines():
        key, index, threshold, score = line.split()
        assert int(index) == len(actual[key])
        actual[key].append((float(threshold), float(score)))

    cases = {
        "probability": (
            make_scorer(weighted_balanced_accuracy, pos_label="ant"),
            "predict_proba",
            Responses(["ant", "zebra"], np.array(
                [[0, 1], [0.25, 0.75], [0.5, 0.5], [0.75, 0.25], [1, 0]], dtype=np.float32
            )),
            ["ant", "ant", "zebra", "ant", "zebra"],
            {"sample_weight": [1, 3, 5, 2, 4]},
            5,
        ),
        "decision": (
            make_scorer(accuracy, pos_label=-3),
            "decision_function",
            Responses([-3, 7], np.array([2, 1, 0, -1, -2], dtype=np.float64)[::-1]),
            [7, -3, 7, 7, -3],
            {},
            9,
        ),
    }
    scorer, method, estimator, y, metadata, _ = cases["probability"]
    cases["explicit_probability"] = (
        scorer, method, estimator, y, metadata,
        np.array([-0.5, 0.5, 0.5, np.nextafter(0.5, 1), 1.5], dtype=np.float64),
    )
    scorer, method, _, y, metadata, _ = cases["decision"]
    cases["explicit_constant"] = (
        scorer, method, Responses([-3, 7], np.full(5, 0.5)), y, metadata,
        np.array([-1, -0.5, -0.25, 0], dtype=np.float32),
    )

    def response(estimator, method, X, *, pos_label):
        return _get_response_values_binary(estimator, X, method, pos_label=pos_label)[0]

    assert actual.keys() == cases.keys()
    for key, (scorer, method, estimator, y, metadata, grid) in cases.items():
        curve = _CurveScorer.from_scorer(scorer, method, grid)
        scores, thresholds = curve._score(response, estimator, None, y, **metadata)
        observed_grid, observed_scores = np.asarray(actual[key]).T
        np.testing.assert_array_equal(observed_grid.astype(thresholds.dtype), thresholds)
        np.testing.assert_allclose(observed_scores, scores, rtol=0, atol=1e-15, err_msg=key)
        if key == "explicit_constant":
            tuned = TunedThresholdClassifierCV(
                estimator, scoring=scorer, response_method=method, thresholds=grid,
                cv="prefit", refit=False, store_cv_results=True,
            ).fit(np.zeros((len(y), 1)), y)
            np.testing.assert_array_equal(tuned.cv_results_["thresholds"], thresholds)
            np.testing.assert_allclose(tuned.cv_results_["scores"], observed_scores, rtol=0, atol=1e-15)
            assert tuned.best_threshold_ == thresholds[np.argmax(observed_scores)]
    print(f"Matched {2 * sum(len(rows) for rows in actual.values())} fold thresholds and scores against sklearn {REVISION}")


if __name__ == "__main__":
    main(sys.argv[1])
