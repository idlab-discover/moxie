# SPDX-License-Identifier: BSD-3-Clause
"""Calibrated classifiers in model selection with independent fit weights."""

from numojo import Item, NDArray, NDArrayStrides, Shape
from std.testing import assert_equal, assert_false, assert_raises
from moxie.calibration import CalibratedClassifierCV, CalibratedCVAdapter, adapt_classifier
from moxie.model_selection import ErrorPolicy, KFold, cross_val_predict, cross_val_score, select_rows
from moxie.naive_bayes import GaussianNB

comptime Array = NDArray[DType.float64]


def main() raises:
    var n = 30
    var X = Array(Shape(n, 2))
    var y = Array(Shape(n))
    var calibration = Array(Shape(n))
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

    var score_metadata = {"scoring_weight": calibration.view()}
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
            test_X, select_rows(y, fold.test), sample_weight=select_rows(calibration, fold.test),
        )
        assert_equal(scores[Item(fold_index)], score)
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
