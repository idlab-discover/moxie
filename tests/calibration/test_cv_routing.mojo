# SPDX-License-Identifier: BSD-3-Clause
"""Calibrated classifiers in model selection with independent fit weights."""

from numojo import Item, NDArray, NDArrayStrides, Shape
from std.testing import assert_equal, assert_false, assert_raises
from moxie._labels import StringTarget
from moxie.calibration import (
    CalibratedClassifierCV, CalibratedCVAdapter, CalibratedNumericClassifierCV,
    CalibratedNumericCVAdapter, CalibratedStringClassifierCV, CalibratedStringCVAdapter,
    adapt_classifier, make_numeric_calibrator,
)
from moxie.base import ClassifierClasses
from moxie.model_selection import (
    ErrorPolicy, KFold, StratifiedKFold, encode_prediction_target,
    cross_val_predict, cross_val_score, select_rows,
)
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain

comptime Array = NDArray[DType.float64]


def main() raises:
    var n = 30
    var X = Array(Shape(n, 2))
    var y = Array(Shape(n))
    var calibration = Array(Shape(n))
    var scoring = Array(Shape(n))
    var training_backing = Array(Shape(2 * n))
    var training = training_backing.view_with_layout(
        Shape(n), NDArrayStrides(-2), 2 * (n - 1),
    )
    for i in range(n):
        var label = i % 3
        X[Item(i, 0)] = Float64(2 * label + i % 7)
        X[Item(i, 1)] = Float64(i % 5 - label)
        y[Item(i)] = Float64(5 * label - 7)
        calibration[Item(i)] = Float64(1 + (i * 5) % 11)
        training[Item(i)] = Float64(1 + (i * 2) % 7)
        scoring[Item(i)] = Float64(1 + (i * 7) % 13)

    var base = GaussianNB()
    _ = base.set_fit_request(sample_weight="training_weight")
    var model = CalibratedClassifierCV(adapt_classifier(base^), cv=2)
    _ = model.set_fit_request(sample_weight=True).set_score_request(sample_weight="scoring_weight")
    var adapter = CalibratedCVAdapter(model)
    comptime Adapter = type_of(adapter)
    var metadata = {
        "sample_weight": calibration.view(),
        "training_weight": training.view(),
    }

    var prediction = cross_val_predict[Adapter](model, X, y, adapter, metadata=metadata)
    var folds = adapter.default_cv(X, y)
    var explicit = cross_val_predict[Adapter](
        model, X, y, adapter, cv=adapter.default_cv(X, y), metadata=metadata,
    )
    var unweighted = cross_val_predict[Adapter](model, X, y, adapter, metadata=Dict[String, Array]())
    var shuffled = cross_val_predict[Adapter](
        model, X, y, adapter, cv=KFold(3, shuffle=True, random_state=17), metadata=metadata,
    )
    for i in range(n):
        assert_equal(prediction[Item(i)], explicit[Item(i)])
        print(prediction[Item(i)], unweighted[Item(i)], shuffled[Item(i)])
    assert_false(model.__sklearn_is_fitted__())

    var score_metadata = {"scoring_weight": scoring.view()}
    var all_weights = metadata.copy()
    all_weights["scoring_weight"] = scoring.view()
    var routed_scores = cross_val_score[Adapter](
        model, X, y, adapter, metadata=all_weights, error_score=ErrorPolicy(True, 0.0),
    )
    var scores = cross_val_score[Adapter](
        model, X, y, adapter, fit_metadata=adapter.route_fit_metadata(model, metadata),
        score_metadata=score_metadata, error_score=ErrorPolicy(True, 0.0),
    )
    for fold_index in range(len(folds)):
        ref fold = folds[fold_index]
        var manual = model.__sklearn_clone__()
        _ = manual.fit(
            select_rows(X, fold.train), select_rows(y, fold.train),
            metadata={
                "sample_weight": select_rows(calibration, fold.train),
                "training_weight": select_rows(training, fold.train),
            },
        )
        var test_X = select_rows(X, fold.test)
        var expected = manual.predict(test_X)
        for i in range(fold.test.size):
            assert_equal(prediction[Item(Int(fold.test[Item(i)]))], expected[Item(i)])
        var score = manual.score(
            test_X, select_rows(y, fold.test), sample_weight=select_rows(scoring, fold.test),
        )
        assert_equal(scores[Item(fold_index)], score)
        assert_equal(routed_scores[Item(fold_index)], score)
        print(scores[Item(fold_index)])

    var unknown = {"scoring_weight": calibration.view()}
    with assert_raises(contains="unexpected metadata"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, metadata=unknown)
    var short = {"training_weight": Array(Shape(3))}
    with assert_raises(contains="inconsistent cross-validation sample weights"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, metadata=short)
    with assert_raises(contains="expected a feature matrix and one label per row"):
        _ = cross_val_predict[Adapter](model, X, calibration.reshape(Shape(3, 10)), adapter, metadata=metadata)
    _ = model.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, metadata=metadata)

    check_strings(X, calibration, training, scoring)
    var integer_labels = NDArray[DType.int64](Shape(n))
    var list_labels = List[Int](capacity=n)
    var float_backing = NDArray[DType.float32](Shape(n * 2))
    var float_labels = float_backing.view_with_layout(
        Shape(n), NDArrayStrides(-2), 2 * (n - 1),
    )
    for i in range(n):
        var label = (1 << 54) + i % 3
        integer_labels[Item(i)] = Int64(label)
        list_labels.append(label)
        float_labels[Item(i)] = Float32(5 * (i % 3) - 7)

    var int_base = GaussianNB[NumericDomain[DType.int64]]()
    _ = int_base.set_fit_request(sample_weight="training_weight")
    var int_model = make_numeric_calibrator(int_base^, cv=2)
    check_numeric(int_model^, X, integer_labels, calibration, training, scoring)

    var list_base = GaussianNB()
    _ = list_base.set_fit_request(sample_weight="training_weight")
    check_numeric(make_numeric_calibrator(list_base^, cv=2), X, list_labels, calibration, training, scoring)

    var float_base = GaussianNB[NumericDomain[DType.float32]]()
    _ = float_base.set_fit_request(sample_weight="training_weight")
    var float_model = make_numeric_calibrator(float_base^, cv=2)
    check_numeric(float_model^, X, float_labels, calibration, training, scoring)

    var double_base = GaussianNB[NumericDomain[DType.float64]]()
    _ = double_base.set_fit_request(sample_weight="training_weight")
    check_numeric(make_numeric_calibrator(double_base^, cv=2), X, y, calibration, training, scoring)


def check_numeric[E: ClassifierClasses & Deinitable, label_dtype: DType](
    var model: CalibratedNumericClassifierCV[E, label_dtype],
    X: Array, y: CalibratedNumericClassifierCV[E, label_dtype].Target,
    calibration: Array, training: Array, scoring: Array,
) raises:
    _ = model.set_fit_request(sample_weight=True).set_score_request(sample_weight="scoring_weight")
    var adapter = CalibratedNumericCVAdapter(model)
    comptime Adapter = type_of(adapter)
    var fit_weights = {
        "sample_weight": calibration.copy(),
        "training_weight": training.copy(),
    }
    var predicted: NDArray[label_dtype] = cross_val_predict[Adapter](
        model, X, y, adapter, metadata=fit_weights,
    )
    var splitter = StratifiedKFold(3, shuffle=True, random_state=17)
    var shuffled = cross_val_predict[Adapter](
        model, X, y, adapter, cv=splitter, split_target=adapter.split_target(y),
        metadata=fit_weights,
    )
    assert_equal(predicted.ndim, 1)
    assert_equal(predicted.size, X.shape[0])
    for i in range(predicted.size):
        print(predicted[Item(i)], shuffled[Item(i)])

    var all_weights = fit_weights.copy()
    all_weights["scoring_weight"] = scoring.copy()
    var scores = cross_val_score[Adapter](
        model, X, y, adapter, metadata=all_weights, error_score=ErrorPolicy(True, 0.0),
    )
    assert_equal(scores.size, 5)
    for i in range(scores.size):
        print(scores[Item(i)])
    assert_false(model.__sklearn_is_fitted__())

    with assert_raises(contains="unexpected metadata"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, metadata=all_weights)
    with assert_raises(contains="inconsistent cross-validation sample weights"):
        _ = cross_val_predict[Adapter](
            model, X, y, adapter, metadata={"training_weight": Array(Shape(3))},
        )
    comptime if Adapter.Target == NDArray[label_dtype]:
        ref labels = rebind[NDArray[label_dtype]](y)
        var columns = labels.reshape(Shape(X.shape[0], 1))
        with assert_raises(contains="expected one-dimensional numeric labels"):
            _ = cross_val_predict[Adapter](
                model, X, rebind[Adapter.Target](columns), adapter, metadata=fit_weights,
            )
    _ = model.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = cross_val_score[Adapter](model, X, y, adapter, metadata=all_weights)


def check_strings(X: Array, calibration: Array, training: Array, scoring: Array) raises:
    var n = X.shape[0]
    var names = ["éland", "ant", "yak"]
    var labels = List[String](capacity=n)
    for i in range(n):
        labels.append(names[i % 3].copy())
    var y = StringTarget(labels)
    var base = GaussianNB[StringDomain]()
    _ = base.set_fit_request(sample_weight="training_weight")
    var model = CalibratedStringClassifierCV(base^, cv=2)
    _ = model.set_fit_request(sample_weight=True).set_score_request(sample_weight="scoring_weight")
    var adapter = CalibratedStringCVAdapter(model)
    comptime Adapter = type_of(adapter)
    var metadata = {
        "sample_weight": calibration.copy(),
        "training_weight": training.copy(),
    }
    var fit_weights = adapter.route_fit_metadata(model, metadata)
    var predicted = cross_val_predict[Adapter](model, X, y, adapter, fit_metadata=fit_weights)
    var shuffled = cross_val_predict[Adapter](
        model, X, y, adapter,
        cv=StratifiedKFold(3, shuffle=True, random_state=17), split_target=encode_prediction_target(y),
        fit_metadata=fit_weights,
    )
    assert_equal(predicted.rank(), 1)
    assert_equal(predicted.rows(), n)
    assert_false(model.__sklearn_is_fitted__())
    for i in range(n):
        print(predicted.get(i), shuffled.get(i))

    metadata["scoring_weight"] = scoring.copy()
    var scores = cross_val_score[Adapter](
        model, X, y, adapter, metadata=metadata, error_score=ErrorPolicy(True, 0.0),
    )
    for i in range(scores.size):
        print(scores[Item(i)])

    # One alias may feed both fit and score. Verify the score route retains it.
    _ = model.set_score_request(sample_weight="training_weight")
    var shared = {"sample_weight": calibration.copy(), "training_weight": training.copy()}
    var routed = adapter.route_scoring_metadata(model, shared, None)
    assert_equal(len(routed[0]), 2)
    assert_equal(len(routed[1]), 1)
    assert_equal(routed[1]["training_weight"][Item(4)], training[Item(4)])

    with assert_raises(contains="unexpected metadata"):
        _ = adapter.route_fit_metadata(model, metadata)
    with assert_raises(contains="unexpected metadata"):
        _ = cross_val_score[Adapter](model, X, y, adapter, metadata=metadata)
    with assert_raises(contains="consistent cross-validation sample weights"):
        _ = cross_val_predict[Adapter](
            model, X, y, adapter, fit_metadata={"training_weight": Array(Shape(3))},
        )
    with assert_raises(contains="expected a feature matrix and one label per row"):
        _ = cross_val_predict[Adapter](model, X, StringTarget(labels, n, 1), adapter)
    _ = model.set_score_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = cross_val_score[Adapter](model, X, y, adapter, metadata=shared)
