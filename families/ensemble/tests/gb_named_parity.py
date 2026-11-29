"""Compare named gradient boosting against the pinned sklearn build."""

from pathlib import Path
import subprocess

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_raises_regex
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from threadpoolctl import threadpool_limits

BUILDS = Path(__file__).resolve().parents[1] / "builds"


def main():
    assert Path(sklearn.__file__).resolve().is_relative_to(BUILDS / "oracle-env")
    rows = np.arange(44)
    signal = ((rows * 7) % 23 - 11).astype(np.float64)
    count = (rows * 3) % 17
    X = pd.DataFrame({"count": count, "signal": signal})
    targets = 3 * signal + count
    labels = (signal + 2 * count >= 16).astype(np.float64)
    weights = (1 + rows % 5) / 4

    def monitor(iteration, estimator, state):
        return iteration == 2

    params = dict(n_estimators=5, random_state=7, subsample=0.75)
    regressor = GradientBoostingRegressor(**params).fit(X, targets, weights, monitor)
    classifier = GradientBoostingClassifier(**params).fit(X, labels, weights, monitor)
    reordered = X[["signal", "count"]]
    for model in (regressor, classifier):
        assert_raises_regex(ValueError, "feature names", model.predict, reordered)
        assert_raises_regex(ValueError, "feature names", lambda: list(model.staged_predict(reordered)))
        assert_array_equal(model.apply(reordered), model.apply(reordered.to_numpy()))

    result = subprocess.run(
        [BUILDS / "test_gb_named", "parity"], check=True, text=True, capture_output=True,
    )
    records = iter(result.stdout.splitlines())
    for model in (regressor, classifier):
        assert_array_equal([next(records) for _ in model.feature_names_in_], model.feature_names_in_)
    assert list(map(int, next(records).split())) == [regressor.n_estimators_, classifier.n_estimators_]
    checked = 0

    def compare(expected, *, exact=False):
        nonlocal checked
        flat = np.asarray(expected).ravel()
        actual = np.fromiter((int(next(records)) for _ in flat), dtype=np.int64).view(np.float64)
        if exact:
            assert_array_equal(actual, flat)
        else:
            assert_allclose(actual, flat, rtol=1e-12, atol=1e-12)
        checked += flat.size

    compare(regressor.score(X, targets, weights))
    compare(classifier.score(X, labels, weights))
    compare(regressor.predict(X))
    compare(regressor.apply(X.to_numpy()), exact=True)
    compare(regressor.oob_scores_)
    for stage in regressor.staged_predict(X):
        compare(stage)
    compare(classifier.predict(X), exact=True)
    compare(classifier.apply(X.to_numpy()), exact=True)
    compare(classifier.decision_function(X))
    compare(classifier.predict_proba(X))
    compare(classifier.predict_log_proba(X))
    compare(classifier.oob_scores_)
    for stage in classifier.staged_predict(X):
        compare(stage, exact=True)
    for stage in classifier.staged_decision_function(X):
        compare(stage)
    for stage in classifier.staged_predict_proba(X):
        compare(stage)
    assert next(records, None) is None
    print(f"PASS: 2 weighted named gradient boosting fits and {checked} value comparisons")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
