"""Shuffled native chain splits consume the default stream in link order."""
import numojo as nm
from std.testing import assert_equal, assert_false
from moxie.utils._random import check_random_state, seed_global_random_state
from moxie.base import clone
from moxie.model_selection import KFold, StratifiedKFold
from moxie.multioutput import ClassifierChain, RegressorChain
from test_estimators import Nearest


def report[dtype: DType](key: String, values: nm.NDArray[dtype]) raises:
    for value in values.tolist():
        print(key, value)


def main() raises:
    var X = nm.zeros[DType.float64](nm.Shape(12, 1))
    var y = nm.zeros[DType.float64](nm.Shape(12, 3))
    var labels = nm.zeros[DType.int64](nm.Shape(12, 3))
    for i in range(12):
        X[nm.Item(i, 0)] = Float64(10 * (1 << i))
        for j in range(3):
            y[nm.Item(i, j)] = Float64((i * (j + 1)) % 13) / 16
            labels[nm.Item(i, j)] = Int64((i // (j + 1)) % 2)

    seed_global_random_state(37)
    var regression = RegressorChain(
        Nearest[DType.float64](), random_order=True, cv=KFold(3, shuffle=True),
    )
    var classification = ClassifierChain(
        Nearest[DType.int64](), random_order=True,
        cv=StratifiedKFold(3, shuffle=True), chain_method="predict_proba",
    )
    var cloned = clone(classification)
    ref splitter = cloned.cv[StratifiedKFold]
    assert_equal(splitter.shuffle, True)
    assert_false(Bool(splitter.random_state))
    assert_false(cloned.__sklearn_is_fitted__())

    for _ in range(2):
        _ = regression.fit(X, y)
        _ = classification.fit(X, labels)
        for link in range(3):
            print("regression_order", regression.order_[link])
            print("classification_order", classification.order_[link])
            report("regression_training", regression.estimators_[link].x)
            report("classification_training", classification.estimators_[link].x)
        report("regression_predictions", regression.predict(X))
        report("classification_predictions", classification.predict(X))

    with check_random_state() as rng:
        report("remaining_stream", rng[].permutation(12))
