"""Compare weighted named inputs with pandas and the pinned sklearn build."""

from pathlib import Path
import subprocess

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

BUILDS = Path(__file__).resolve().parents[1] / "builds"


def fixture(rows, validation, storage):
    rows = np.arange(rows)
    signal = (rows * 7) % 19 - 9
    code = rows % (4 if validation else 3)
    data = {"code": code, "extra": 100.0, "signal": signal} if validation else {
        "signal": signal, "code": code,
    }
    if storage == 2:
        dictionary = ["a", "b", "c", "unseen"] if validation else ["c", "b", "a", "unused"]
        text_codes = code if validation else 2 - code
        data["code"] = pd.Categorical.from_codes(
            np.where(rows % 7 == 0, -1, text_codes), categories=dictionary,
        )
    elif storage == 3:
        data["code"] = pd.Categorical(2**53 + code)
    return pd.DataFrame(data), signal + 9 * code, ((signal > 0) + code) % 3 - 1, (1 + rows % 5) / 4


def main():
    assert Path(sklearn.__file__).resolve().is_relative_to(BUILDS / "oracle-env")
    result = subprocess.run(
        [BUILDS / "test_hgb_named", "parity"], check=True, capture_output=True, text=True,
    )
    records = iter(result.stdout.splitlines())
    checked = 0

    def compare(values, exact=False):
        nonlocal checked
        flat = np.asarray(values).ravel()
        actual = np.array([next(records) for _ in flat], dtype=np.int64).view(np.float64)
        if exact:
            assert_array_equal(actual, flat)
        else:
            assert_allclose(actual, flat, atol=1e-12, rtol=1e-12)
        checked += len(flat)

    with threadpool_limits(limits=1):
        for storage in range(4):
            train, regression, labels, weights = fixture(72, False, storage)
            holdout, val_regression, val_labels, val_weights = fixture(19, True, storage)
            validation = holdout if storage else holdout[list(train.columns)]
            params = dict(
                max_iter=5, min_samples_leaf=3, early_stopping=True, random_state=8,
                categorical_features=["code"] if storage == 1 else "from_dtype",
            )
            validation_args = dict(X_val=validation, sample_weight_val=val_weights)
            regressor = HistGradientBoostingRegressor(**params).fit(
                train, regression, weights, y_val=val_regression, **validation_args,
            )
            classifier = HistGradientBoostingClassifier(**params).fit(
                train, labels, weights, y_val=val_labels, **validation_args,
            )
            for model in (regressor, classifier):
                assert [next(records) for _ in model.feature_names_in_] == list(model.feature_names_in_)
            assert list(map(int, next(records).split())) == [regressor.n_iter_, classifier.n_iter_]
            for model in (regressor, classifier):
                record = next(records)
                if model.is_categorical_ is None:
                    assert record == "none"
                else:
                    assert_array_equal(list(map(int, record.split())), model.is_categorical_)
            compare(regressor.score(validation, val_regression, val_weights))
            compare(classifier.score(validation, val_labels, val_weights), exact=True)
            for model in (regressor, classifier):
                compare(model.train_score_)
                compare(model.validation_score_)
            for stages, exact in (
                (regressor.staged_predict(validation), False),
                (classifier.staged_predict(validation), True),
                (classifier.staged_predict_proba(validation), False),
                (classifier.staged_decision_function(validation), False),
            ):
                for stage in stages:
                    compare(stage, exact)
            compare(regressor.predict(validation))
            compare(classifier.predict(validation), exact=True)
            compare(classifier.predict_proba(validation))
            compare(classifier.decision_function(validation))
    assert next(records, None) is None
    print(f"PASS: 8 named histogram boosting fits, {checked} scores and predictions")


if __name__ == "__main__":
    main()
