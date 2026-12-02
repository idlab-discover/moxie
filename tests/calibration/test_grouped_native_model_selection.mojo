# SPDX-License-Identifier: BSD-3-Clause
"""Nested grouped CV preserves native labels and routes fold-local weights."""

from grouped_search import check_search
from numojo import Item, NDArray, Shape
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises
from moxie.calibration import (
    CalibratedNumericClassifierCV, CalibratedNumericCVAdapter, CalibratedStringClassifierCV,
    GroupedCalibratedNumericCVAdapter, GroupedCalibratedStringCVAdapter,
    GroupedCalibrationMetadata,
)
from moxie.utils.multiclass import StringTarget
from moxie.model_selection import (
    CVResult, DefaultCVAdapter, ErrorPolicy, GroupKFold, SplitLabels,
    cross_val_predict, cross_val_score, cross_validate, select_rows,
)
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain

comptime Array = NDArray[DType.float64]
comptime Indices = NDArray[DType.int64]
comptime Upper = Int64(9007199254740992)
comptime UnsignedUpper = UInt64(9223372036854779904)


def evaluate[A: DefaultCVAdapter](
    model: A.Scorer.Estimator, X: A.Scorer.Input, y: A.Scorer.Target,
    adapter: A, outer: Indices, fit: A.Scorer.Metadata, score: A.Scorer.Metadata,
    var split_target: Optional[Indices] = None,
) raises -> CVResult[A.Scorer.Estimator]:
    var result = cross_validate[A](
        model, X, y, adapter, cv=GroupKFold(3), groups=outer.copy(),
        split_target=split_target.copy(),
        fit_metadata=fit, score_metadata=score, return_estimator=True, return_indices=True,
        error_score=ErrorPolicy(True, 0.0),
    )
    var scores = cross_val_score[A](
        model, X, y, adapter, cv=GroupKFold(3), groups=outer.copy(),
        split_target=split_target^,
        fit_metadata=fit, score_metadata=score, error_score=ErrorPolicy(True, 0.0),
    )
    for fold in range(3):
        assert_equal(result.scores.test_scores[Item(0, fold, 0)], scores[Item(fold)])
        print("score", scores[Item(fold)])
    return result^


def check_numeric[dtype: DType](
    X: Array, outer: Indices, fit: GroupedCalibrationMetadata, score: GroupedCalibrationMetadata,
    first_label: Scalar[dtype],
) raises:
    var y = NDArray[dtype](Shape(X.shape[0], 1))
    for row in range(X.shape[0]):
        y[Item(row, 0)] = first_label + Scalar[dtype](row % 2)
    var base = GaussianNB[NumericDomain[dtype]]()
    _ = base.set_fit_request(sample_weight="train_weight")
    var model = CalibratedNumericClassifierCV[type_of(base), dtype](base^, cv=GroupKFold(2))
    _ = model.set_fit_request(sample_weight="calibration_weight")
    _ = model.set_score_request(sample_weight="score_weight")
    var adapter = GroupedCalibratedNumericCVAdapter(model, X)
    comptime Adapter = type_of(adapter)
    var codes = adapter.split_target(y)
    assert_equal(codes.shape, Shape(X.shape[0]))
    for row in range(X.shape[0]):
        assert_equal(codes.item(row), Int64(row % 2))
    var ordinary = CalibratedNumericCVAdapter(model, X)
    var stratified = ordinary.default_cv(X, y)
    for fold in range(len(stratified)):
        for row in range(stratified[fold].test.size):
            print("stratified", fold, stratified[fold].test.item(row))
    with assert_raises(contains="groups are required"):
        _ = cross_val_predict[Adapter](model, X, y, adapter)
    var result = evaluate[Adapter](model, X, y, adapter, outer, fit, score, codes.copy())
    var predicted = cross_val_predict[Adapter](
        model, X, y, adapter, cv=GroupKFold(3), groups=outer.copy(), fit_metadata=fit,
        split_target=codes.copy(),
    )
    assert_equal(predicted.shape, Shape(X.shape[0]))
    check_search[Adapter, type_of(model)](
        model, X, y, adapter, outer, fit, score, codes, X,
    )
    assert_false(model.__sklearn_is_fitted__())
    for fold in range(3):
        ref test = result.indices.value()[fold].test
        ref fitted = result.estimators.value()[fold]
        var classes = fitted.get_classes()
        assert_equal(classes.item(0), first_label)
        assert_equal(classes.item(1), first_label + Scalar[dtype](1))
        var p = fitted.predict_proba(select_rows(X, test))
        assert_equal(p.shape, Shape(test.size, 2))
        for i in range(test.size):
            var row = Int(test[Item(i)])
            print("row", row, predicted[Item(row)], p[Item(i, 0)], p[Item(i, 1)])


def check_string(
    X: NDArray[DType.float32], outer: Indices,
    fit: GroupedCalibrationMetadata, score: GroupedCalibrationMetadata,
) raises:
    var labels = List[String](capacity=X.shape[0])
    for row in range(X.shape[0]):
        labels.append("ant" if row % 2 == 0 else "zebra")
    var y = StringTarget(labels^, X.shape[0], 1)
    var base = GaussianNB[StringDomain]()
    _ = base.set_fit_request(sample_weight="train_weight")
    var model = CalibratedStringClassifierCV(base^, cv=GroupKFold(2))
    _ = model.set_fit_request(sample_weight="calibration_weight")
    _ = model.set_score_request(sample_weight="score_weight")
    var adapter = GroupedCalibratedStringCVAdapter(model, X)
    comptime Adapter = type_of(adapter)
    assert_equal(adapter.split_target(y).item(1), 1)
    with assert_raises(contains="groups are fit metadata"):
        _ = adapter.default_scorer().score(model, X, y, fit)
    var result = evaluate[Adapter](model, X, y, adapter, outer, fit, score)
    var predicted = cross_val_predict[Adapter](
        model, X, y, adapter, cv=GroupKFold(3), groups=outer.copy(), fit_metadata=fit,
    )
    assert_equal(predicted.rows(), X.shape[0])
    assert_equal(predicted.columns(), 1)
    check_search[Adapter, type_of(model)](
        model, X, y, adapter, outer, fit, score, adapter.split_target(y), X.astype[DType.float64](),
    )
    assert_false(model.__sklearn_is_fitted__())
    for fold in range(3):
        ref test = result.indices.value()[fold].test
        ref fitted = result.estimators.value()[fold]
        var classes = fitted.get_classes()
        assert_equal(classes.get(0), "ant")
        assert_equal(classes.get(1), "zebra")
        var p = fitted.predict_proba(select_rows(X, test))
        assert_equal(p.shape, Shape(test.size, 2))
        for i in range(test.size):
            var row = Int(test[Item(i)])
            print("row", row, predicted.get(row), p[Item(i, 0)], p[Item(i, 1)])


def main() raises:
    var X = Array(Shape(36, 2))
    var outer = Indices(Shape(36))
    var inner = Indices(Shape(36))
    var calibration_weights = Array(Shape(36))
    var training_weights = Array(Shape(36))
    var scoring_weights = Array(Shape(36))
    for row in range(36):
        var label = row % 2
        X[Item(row, 0)] = Float64((row * 17) % 29 + 5 * label) / 8
        X[Item(row, 1)] = Float64((row * 11) % 19 + 3 * label) / 4
        outer[Item(row)] = Int64(row // 4)
        inner[Item(row)] = Upper + Int64((row // 4 + row % 4) % 9)
        calibration_weights[Item(row)] = Float64(1 + row % 5)
        training_weights[Item(row)] = Float64(1 + row % 7)
        scoring_weights[Item(row)] = Float64(1 + row % 11)
    var fit = GroupedCalibrationMetadata(groups=SplitLabels(inner^), weights={
        "calibration_weight": calibration_weights^,
        "train_weight": training_weights^,
    })
    var score = GroupedCalibrationMetadata(groups=None, weights={"score_weight": scoring_weights^})
    var arguments = argv()
    if len(arguments) == 1:
        check_numeric(X, outer, fit, score, Upper)
        check_numeric(X, outer, fit, score, UnsignedUpper)
        check_string(X.astype[DType.float32](), outer, fit, score)
    elif arguments[1] == "numeric":
        check_numeric(X, outer, fit, score, Upper)
    elif arguments[1] == "uint64":
        check_numeric(X, outer, fit, score, UnsignedUpper)
    else:
        assert_equal(arguments[1], "string")
        check_string(X.astype[DType.float32](), outer, fit, score)
