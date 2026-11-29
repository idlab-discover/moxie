# SPDX-License-Identifier: BSD-3-Clause
"""Exercise typed LogisticRegression through the dense calibration adapter."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.base import clone
from moxie.calibration import (
    CalibratedClassifierCV, CalibrationEstimator, adapt_classifier,
)
from moxie.frozen import FrozenEstimator
from moxie.linear_model import LogisticRegression

comptime Array = nm.NDArray[DType.float64]


def features(start: Int, size: Int, classes: Int) raises -> Array:
    var X = Array(nm.Shape(size, 2))
    for row in range(size):
        var i = start + row
        X[nm.Item(row, 0)] = Float64(3 * (i % classes) + i % 11) / 4.0
        X[nm.Item(row, 1)] = Float64(2 * (i % classes) + (i * i) % 17) / 4.0
    return X^


def labels(start: Int, size: Int, classes: Int) raises -> Array:
    var y = Array(nm.Shape(size))
    for row in range(size):
        y[nm.Item(row)] = Float64(7 * ((start + row) % classes) - 3)
    return y^


def report[E: CalibrationEstimator](
    name: String, model: CalibratedClassifierCV[E], X: Array, y: Array, classes: Int,
) raises:
    var ordered = model.get_classes()
    var probabilities = model.predict_proba(X)
    var predictions = model.predict(X)
    assert_equal(ordered.shape, nm.Shape(classes))
    assert_equal(probabilities.shape, nm.Shape(y.size, classes))
    assert_equal(predictions.shape, y.shape)
    assert_false(clone(model).__sklearn_is_fitted__())
    print(name, model.score(X, y))
    for col in range(classes):
        print(ordered.item(col))
    for row in range(y.size):
        print(predictions.item(row))
        for col in range(classes):
            print(probabilities.item(row, col))


def main() raises:
    var X = features(0, 48, 2)
    var y = labels(0, 48, 2)
    var query = features(48, 16, 2)
    var truth = labels(48, 16, 2)
    var weights = Array(y.shape)
    for row in range(y.size):
        weights[nm.Item(row)] = Float64(1 + row % 5)

    var adapter = adapt_classifier(
        LogisticRegression[DType.float32, DType.int32](tol=1e-9, max_iter=500)
    )
    assert_false(adapter.uses_probabilities())
    with assert_raises(contains="NotFittedError"):
        _ = adapter.class_labels()
    var calibrated = CalibratedClassifierCV(adapter^, cv=3, ensemble=False)
    _ = calibrated.fit(X, y, sample_weight=weights)
    assert_false(calibrated.estimator.estimator().__sklearn_is_fitted__())
    assert_true(calibrated.calibrated_classifiers_[0].estimator.estimator().__sklearn_is_fitted__())
    var invalid = y.copy()
    invalid[nm.Item(0)] = 2147483648.0
    invalid[nm.Item(2)] = 2147483648.0
    invalid[nm.Item(4)] = 2147483648.0
    with assert_raises(contains="integer dtype range"):
        _ = calibrated.fit(X, invalid, sample_weight=weights)
    report("weighted_float32", calibrated, query, truth, 2)

    var train_x = features(0, 48, 3)
    var train_y = labels(0, 48, 3)
    var calibration_x = features(48, 24, 3)
    var calibration_y = labels(48, 24, 3)
    var multiclass_query = features(72, 16, 3)
    var multiclass_truth = labels(72, 16, 3)
    var base = LogisticRegression[DType.float32, DType.float32](tol=1e-9, max_iter=500)
    _ = base.fit(train_x.astype[DType.float32](), train_y.astype[DType.float32]())
    var frozen = CalibratedClassifierCV(adapt_classifier(FrozenEstimator(base^)), cv=3)
    _ = frozen.fit(calibration_x, calibration_y)
    assert_equal(len(frozen.calibrated_classifiers_), 1)
    assert_true(clone(frozen).estimator.estimator().__sklearn_is_fitted__())
    report("frozen_float32", frozen, multiclass_query, multiclass_truth, 3)

    var default_adapter = adapt_classifier(LogisticRegression(tol=1e-9, max_iter=500))
    var default_model = CalibratedClassifierCV(default_adapter^, cv=3)
    _ = default_model.fit(X, y)
    report("default", default_model, query, truth, 2)

    var default_base = LogisticRegression(tol=1e-9, max_iter=500)
    _ = default_base.fit(X, y.astype[DType.int64]())
    var default_frozen = CalibratedClassifierCV(
        adapt_classifier(FrozenEstimator(default_base^)), cv=3,
    )
    _ = default_frozen.fit(query, truth)
    report("frozen_default", default_frozen, X, y, 2)
