"""Compare composed threshold responses with the pinned scikit-learn revision."""

import ast
from pathlib import Path
import subprocess
import sys

import numpy as np
import sklearn
from sklearn.model_selection import (
    FixedThresholdClassifier,
    GridSearchCV,
    RandomizedSearchCV,
    TunedThresholdClassifierCV,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REFERENCE = Path(__file__).resolve().parents[3] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def main(executable):
    for module in (
        "sklearn/pipeline.py",
        "sklearn/model_selection/_classification_threshold.py",
        "sklearn/model_selection/_search.py",
        "sklearn/svm/_base.py",
    ):
        expected = subprocess.check_output(
            ["git", "-C", REFERENCE, "show", f"{REVISION}:{module}"]
        )
        assert (Path(sklearn.__file__).parent.parent / module).read_bytes() == expected

    X = np.array([-4, -3, -2, -0.8, -0.4, -0.25, 0.25, 0.4, 0.8, 2, 3, 4]).reshape(-1, 1)
    y = np.repeat([-3.0, 7.0], 6)
    query = np.array([-3, -1, 0, 0.15, 0.45, 1, 3]).reshape(-1, 1)
    output = subprocess.check_output([executable], text=True)
    actual = {}
    for line in output.splitlines():
        key, first, remaining = line.split(maxsplit=2)
        if key == "tuned-pipeline":
            score, prediction = remaining.split(maxsplit=1)
            actual[key] = (float(first), float(score), ast.literal_eval(prediction))
        else:
            actual[key, ast.literal_eval(first)] = ast.literal_eval(remaining)

    for probability in (False, True):
        pipe = make_pipeline(
            StandardScaler(), StandardScaler(),
            SVC(kernel="linear", probability=probability, random_state=23),
        )
        params = {"probability": [probability]}
        svc = SVC(kernel="linear", probability=not probability, random_state=23)
        grid = GridSearchCV(svc, params, cv=3)
        random = RandomizedSearchCV(svc, params, n_iter=1, random_state=23, cv=3)
        for name, estimator, initial in (
            ("pipeline", pipe, probability),
            ("grid", grid, not probability),
            ("random", random, not probability),
        ):
            assert hasattr(estimator, "predict_proba") == initial
            fixed = FixedThresholdClassifier(estimator, threshold=0.6).fit(X, y)
            assert hasattr(fixed.estimator_, "predict_proba") == probability
            np.testing.assert_array_equal(actual[name, probability], fixed.predict(query))

        no_refit = GridSearchCV(
            SVC(kernel="linear", probability=True, random_state=23),
            params, cv=3, refit=False,
        )
        assert not hasattr(no_refit, "predict_proba")
        assert not hasattr(no_refit.fit(X, y), "predict_proba")

        if not probability:
            tuned = TunedThresholdClassifierCV(
                pipe, cv=3, thresholds=11, scoring="accuracy"
            ).fit(X, y)
            threshold, score, predictions = actual["tuned-pipeline"]
            np.testing.assert_allclose(threshold, tuned.best_threshold_, rtol=0, atol=1e-12)
            np.testing.assert_allclose(score, tuned.best_score_, rtol=0, atol=1e-15)
            np.testing.assert_array_equal(predictions, tuned.predict(query))
    print("PASS six fixed-threshold predictions and tuned pipeline cutoff, score and predictions")


if __name__ == "__main__":
    main(sys.argv[1])
