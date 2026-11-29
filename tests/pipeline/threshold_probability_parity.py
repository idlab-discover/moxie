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
    StratifiedKFold,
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
    mixed_points = {False: [], True: []}
    for line in output.splitlines():
        key, first, remaining = line.split(maxsplit=2)
        if key == "tuned-pipeline":
            score, prediction = remaining.split(maxsplit=1)
            actual[key] = (float(first), float(score), ast.literal_eval(prediction))
        elif key == "mixed":
            cutoff, score, prediction = remaining.split(maxsplit=2)
            actual[key, ast.literal_eval(first)] = (
                float(cutoff), float(score), ast.literal_eval(prediction)
            )
        elif key == "mixed-point":
            mixed_points[ast.literal_eval(first)].append(tuple(map(float, remaining.split())))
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
    mixed_search(actual, mixed_points, y)
    print("PASS six fixed-threshold cases and tuned pipeline and mixed-response search parity")


def mixed_search(actual, mixed_points, y):
    X = np.array([
        [-2.5, -2.125], [-2.125, 2.375], [-1.375, -0.125], [0.125, 2],
        [0.375, -1.75], [0.5, 0.5], [-1, -2.375], [2.25, 2.375],
        [0.375, 0.5], [-0.375, 2.125], [0.625, -0.875], [-1.5, -1.375],
    ])
    params = [{"C": [0.0625], "probability": [True]}, {"C": [8.0], "probability": [False]}]

    def search():
        return GridSearchCV(SVC(kernel="linear", probability=False, random_state=23), params, cv=3)

    winners = [
        hasattr(search().fit(X[train], y[train]), "predict_proba")
        for train, _ in StratifiedKFold(3).split(X, y)
    ]
    assert winners == [True, True, False]
    for explicit, thresholds in (
        (False, 11),
        (True, np.array([-1, -0.25, 0, 0.5, 0.75, 1.5], dtype=np.float32)),
    ):
        model = TunedThresholdClassifierCV(
            search(), cv=3, scoring="accuracy", thresholds=thresholds, store_cv_results=True
        ).fit(X, y)
        assert not hasattr(model.estimator_, "predict_proba")
        threshold, score, predictions = actual["mixed", explicit]
        np.testing.assert_allclose(threshold, model.best_threshold_, rtol=0, atol=1e-12)
        np.testing.assert_allclose(score, model.best_score_, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(predictions, model.predict(X))
        np.testing.assert_allclose(
            mixed_points[explicit], np.column_stack(
                [model.cv_results_["thresholds"], model.cv_results_["scores"]]
            ), rtol=0, atol=1e-12,
        )


if __name__ == "__main__":
    main(sys.argv[1])
