# SPDX-License-Identifier: BSD-3-Clause
"""Outer CV selects inner calibration groups and weights in training-row order."""

from grouped_search import check_search
from numojo import Item, NDArray, Shape, zeros
from std.testing import assert_equal, assert_false, assert_raises
from moxie.calibration import (
    CalibratedClassifierCV, GroupedCalibratedCVAdapter, GroupedCalibrationMetadata,
    adapt_classifier,
)
from moxie.model_selection import (
    ErrorPolicy, GroupKFold, SplitLabels, cross_val_predict, cross_val_score,
    cross_validate, select_rows,
)
from moxie.naive_bayes import GaussianNB, NumericDomain

comptime Array = NDArray[DType.float64]
comptime Indices = NDArray[DType.int64]


def main() raises:
    var X = Array(Shape(36, 2))
    var y = Array(Shape(36))
    var outer_groups = Indices(Shape(36))
    var inner_groups = Indices(Shape(36))
    var calibration_weights = Array(Shape(36))
    var training_weights = Array(Shape(36))
    var scoring_weights = Array(Shape(36))
    for row in range(36):
        var label = row % 2
        X[Item(row, 0)] = Float64((row * 17) % 29 + 5 * label) / 8
        X[Item(row, 1)] = Float64((row * 11) % 19 + 3 * label) / 4
        y[Item(row)] = Float64(5 * label - 2)
        outer_groups[Item(row)] = Int64(row // 4)
        inner_groups[Item(row)] = Int64(9007199254740992) + Int64((row // 4 + row % 4) % 9)
        calibration_weights[Item(row)] = Float64(1 + row % 5)
        training_weights[Item(row)] = Float64(1 + row % 7)
        scoring_weights[Item(row)] = Float64(1 + row % 11)

    var estimator = GaussianNB[NumericDomain[DType.float64]]()
    _ = estimator.set_fit_request(sample_weight="train_weight")
    var model = CalibratedClassifierCV(adapt_classifier(estimator^), cv=GroupKFold(2))
    _ = model.set_fit_request(sample_weight="calibration_weight")
    _ = model.set_score_request(sample_weight="score_weight")
    var adapter = GroupedCalibratedCVAdapter(model)
    comptime Adapter = type_of(adapter)
    var groups = SplitLabels(inner_groups)
    var fit = GroupedCalibrationMetadata(groups=groups.copy(), weights={
        "calibration_weight": calibration_weights^,
        "train_weight": training_weights^,
    })
    var score = GroupedCalibrationMetadata(groups=None, weights={"score_weight": scoring_weights^})
    var splitter = GroupKFold(3)
    var bad_groups = GroupedCalibrationMetadata(groups=SplitLabels(zeros[DType.int64](Shape(1))))
    with assert_raises(contains="inconsistent cross-validation groups"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, fit_metadata=bad_groups)
    var bad_rank = GroupedCalibrationMetadata(groups=SplitLabels(zeros[DType.int64](Shape(36, 1))))
    with assert_raises(contains="groups must be rank one"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, fit_metadata=bad_rank)
    with assert_raises(contains="groups are required"):
        _ = cross_val_predict[Adapter](model, X, y, adapter)
    var invalid_fit = fit.copy()
    invalid_fit.weights["unknown"] = fit.weights["train_weight"].copy()
    with assert_raises(contains="unexpected metadata: unknown"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, fit_metadata=invalid_fit)
    var invalid_score = GroupedCalibrationMetadata(groups=groups.copy())
    with assert_raises(contains="groups are fit metadata"):
        _ = adapter.default_scorer().score(model, X, y, invalid_score)

    var result = cross_validate[Adapter](
        model, X, y, adapter, cv=splitter, groups=outer_groups.view(), fit_metadata=fit,
        score_metadata=score, return_estimator=True, return_indices=True,
        error_score=ErrorPolicy(True, 0.0),
    )
    var scores = cross_val_score[Adapter](
        model, X, y, adapter, cv=splitter, groups=outer_groups.view(), fit_metadata=fit,
        score_metadata=score, error_score=ErrorPolicy(True, 0.0),
    )
    var predicted = cross_val_predict[Adapter](
        model, X, y, adapter, cv=splitter, groups=outer_groups.view(), fit_metadata=fit,
    )
    var X32 = X.astype[DType.float32]()
    var adapter32 = GroupedCalibratedCVAdapter(model, X32)
    var predicted32 = cross_val_predict[type_of(adapter32)](
        model, X32, y, adapter32, cv=splitter, groups=outer_groups.view(), fit_metadata=fit,
    )
    assert_equal(predicted32.tolist(), predicted.tolist())
    assert_equal(predicted.ndim, 1)
    assert_equal(predicted.size, y.size)
    check_search[Adapter, type_of(model)](
        model, X, y, adapter, outer_groups, fit, score, adapter.split_target(y), X,
    )
    assert_false(model.__sklearn_is_fitted__())
    for fold in range(3):
        ref indices = result.indices.value()[fold]
        ref fitted = result.estimators.value()[fold]
        var probabilities = fitted.predict_proba(select_rows(X, indices.test))
        assert_equal(probabilities.shape[1], 2)
        assert_equal(len(fitted.calibrated_classifiers_), 2)
        assert_equal(result.scores.test_scores[Item(0, fold, 0)], scores[Item(fold)])
        print("score", scores[Item(fold)])
        for i in range(indices.test.size):
            var row = Int(indices.test[Item(i)])
            print("row", row, predicted[Item(row)], probabilities[Item(i, 0)], probabilities[Item(i, 1)])
