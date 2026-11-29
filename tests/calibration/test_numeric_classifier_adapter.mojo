# SPDX-License-Identifier: BSD-3-Clause
"""Calibrate dense classifiers through shared ordered class metadata."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.base import ClassifierClasses, clone
from moxie.calibration import (
    CalibratedClassifierCV, CalibratedNumericClassifierCV, CalibrationDisplay,
    CalibrationEstimator, adapt_classifier, make_numeric_calibrator,
)
from moxie.frozen import FrozenEstimator
from moxie.gaussian_process import GaussianProcessClassifier
from moxie.linear_model import RidgeClassifier
from moxie.neural_network import MLPClassifier

comptime Array = nm.NDArray[DType.float64]


def fixture(start: Int, size: Int) raises -> Tuple[Array, Array]:
    var X = Array(nm.Shape(size, 2))
    var y = Array(nm.Shape(size))
    for row in range(size):
        var index = row + start
        var code = index % 2
        X[nm.Item(row, 0)] = Float64(8 * code + index % 11) / 4
        X[nm.Item(row, 1)] = Float64(3 * code + index * index % 17) / 4
        y[nm.Item(row)] = Float64(7 * code - 3)
    return (X^, y^)


def report[E: CalibrationEstimator](
    name: String, model: CalibratedClassifierCV[E], X: Array, y: Array,
) raises:
    var classes = model.get_classes()
    var predictions = model.predict(X)
    var probabilities = model.predict_proba(X)
    assert_equal(probabilities.shape, nm.Shape(y.size, 2))
    assert_equal(predictions.shape, y.shape)
    print(name, classes.item(0), classes.item(1), model.score(X, y))
    for row in range(y.size):
        print(predictions.item(row), probabilities.item(row, 0), probabilities.item(row, 1))


def mlp[label_dtype: DType = DType.int32]() raises -> MLPClassifier[DType.float32, label_dtype]:
    return MLPClassifier[DType.float32, label_dtype](
        [3], activation="tanh", solver="adam", batch_size=8,
        learning_rate_init=0.02, max_iter=40, tol=0, random_state=42,
    )


def check_mlp(
    X: Array, y: Array, weights: Array, query: Array, truth: Array,
) raises:
    var adapter = adapt_classifier(mlp())
    assert_true(adapter.uses_probabilities())
    assert_equal(adapter.display_name(), "MLPClassifier")
    with assert_raises(contains="NotFittedError"):
        _ = adapter.class_labels()

    var ordinary = CalibratedClassifierCV(adapter^, cv=3, ensemble=False)
    _ = ordinary.fit(X, y, sample_weight=weights)
    var predictions = ordinary.predict(query)
    _ = ordinary.fit(X, y, sample_weight=weights)
    var refit_predictions = ordinary.predict(query)
    for row in range(predictions.size):
        assert_equal(refit_predictions.item(row), predictions.item(row))
    assert_false(clone(ordinary).__sklearn_is_fitted__())
    report("mlp", ordinary, query, truth)

    var prefit = fixture(50, 28)
    var base = mlp()
    _ = base.fit(prefit[0].astype[DType.float32](), prefit[1].astype[DType.int32]())
    var frozen = adapt_classifier(FrozenEstimator(base^))
    assert_true(frozen.uses_probabilities())
    assert_equal(frozen.class_labels().item(0), -3.0)
    var calibrated_frozen = CalibratedClassifierCV(frozen^, cv=3)
    _ = calibrated_frozen.fit(X, y)
    assert_equal(len(calibrated_frozen.calibrated_classifiers_), 1)
    report("frozen_mlp", calibrated_frozen, query, truth)


def report_native[E: ClassifierClasses & Deinitable, label_dtype: DType, expected_dtype: DType](
    name: String, model: CalibratedNumericClassifierCV[E, label_dtype],
    X: nm.NDArray[DType.float32], y: nm.NDArray[expected_dtype],
) raises:
    comptime Model = CalibratedNumericClassifierCV[E, label_dtype]
    comptime Labels = nm.NDArray[expected_dtype]
    comptime assert label_dtype == expected_dtype
    comptime assert Model.Target == Labels
    var classes = rebind_var[Labels](model.get_classes())
    var predictions = rebind_var[Labels](model.predict(X))
    var probabilities = model.predict_proba(X)
    assert_equal(classes.shape, nm.Shape(2))
    assert_equal(predictions.shape, y.shape)
    assert_equal(probabilities.shape, nm.Shape(y.size, 2))
    print(
        name, classes.item(0).cast[DType.int64](), classes.item(1).cast[DType.int64](),
        model.score(X, rebind[Model.Target](y)),
    )
    for row in range(y.size):
        print(predictions.item(row).cast[DType.int64](), probabilities.item(row, 0), probabilities.item(row, 1))


def wide_labels(y: Array) raises -> nm.NDArray[DType.int64]:
    var labels = nm.NDArray[DType.int64](y.shape)
    for row in range(y.size):
        labels[nm.Item(row)] = Int64(9007199254740992) + Int64(y.item(row) > 0)
    return labels^


def check_native_mlp(
    X: Array, y: Array, weights: Array, query: Array, truth: Array,
) raises:
    var features = X.astype[DType.float32]()
    var query32 = query.astype[DType.float32]()
    var labels = nm.NDArray[DType.bool](y.shape)
    var expected = nm.NDArray[DType.bool](truth.shape)
    for row in range(y.size):
        labels[nm.Item(row)] = Scalar[DType.bool](y.item(row) > 0)
    for row in range(truth.size):
        expected[nm.Item(row)] = Scalar[DType.bool](truth.item(row) > 0)
    var ordinary = make_numeric_calibrator(mlp[DType.bool](), cv=3, ensemble=False)
    with assert_raises(contains="NotFittedError"):
        _ = ordinary.get_classes()
    _ = ordinary.fit(features, labels, sample_weight=weights.copy())
    assert_false(clone(ordinary).__sklearn_is_fitted__())
    report_native("bool_mlp", ordinary, query32, expected)

    var prefit = fixture(50, 28)
    var base = mlp[DType.int64]()
    _ = base.fit(prefit[0].astype[DType.float32](), wide_labels(prefit[1]))
    var frozen = make_numeric_calibrator(FrozenEstimator(base^), cv=3)
    var wide = wide_labels(y)
    _ = frozen.fit(features, wide)
    var invalid = wide.copy()
    for row in range(1, invalid.size, 2):
        invalid[nm.Item(row)] = 9007199254740994
    with assert_raises(contains="previously unseen label"):
        _ = frozen.fit(features, invalid)
    report_native("wide_frozen_mlp", frozen, query32, wide_labels(truth))


def main() raises:
    var train = fixture(0, 36)
    var query = fixture(36, 14)
    var weights = Array(train[1].shape)
    for row in range(weights.size):
        weights[nm.Item(row)] = Float64(1 + row % 5)

    var ridge = adapt_classifier(
        RidgeClassifier[DType.float32, DType.int32](solver="cholesky")
    )
    assert_false(ridge.uses_probabilities())
    with assert_raises(contains="NotFittedError"):
        _ = ridge.class_labels()
    var calibrated_ridge = CalibratedClassifierCV(ridge^, cv=3, ensemble=False)
    _ = calibrated_ridge.fit(train[0], train[1], sample_weight=weights)
    assert_false(clone(calibrated_ridge).__sklearn_is_fitted__())
    var invalid = train[1].copy()
    for row in range(0, invalid.size, 2):
        invalid[nm.Item(row)] = 2147483648.0
    with assert_raises(contains="integer dtype range"):
        _ = calibrated_ridge.fit(train[0], invalid, sample_weight=weights)
    report("ridge", calibrated_ridge, query[0], query[1])

    var gpc = adapt_classifier(GaussianProcessClassifier(optimizer=None))
    assert_true(gpc.uses_probabilities())
    var calibrated_gpc = CalibratedClassifierCV(gpc^, cv=3)
    _ = calibrated_gpc.fit(train[0], train[1])
    report("gpc", calibrated_gpc, query[0], query[1])

    var fitted = calibrated_gpc.calibrated_classifiers_[0].estimator.copy()
    var display = CalibrationDisplay.from_estimator(fitted, query[0], query[1], n_bins=4)
    assert_equal(display.estimator_name.value(), "GaussianProcessClassifier")
    assert_equal(display.pos_label.value(), 4.0)
    var probabilities = fitted.estimator().predict_proba(query[0])
    for row in range(query[1].size):
        assert_equal(display.y_prob.item(row), probabilities.item(row, 1))

    check_mlp(train[0], train[1], weights, query[0], query[1])
    check_native_mlp(train[0], train[1], weights, query[0], query[1])
