# SPDX-License-Identifier: BSD-3-Clause
"""Typed base fit arguments through ensemble folds and pooled refits."""

import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.base import clone
from moxie.calibration import (
    CalibratedClassifierCV,
    CalibratedNumericClassifierCV,
    CalibratedStringClassifierCV,
    CalibrationEstimator,
    CalibrationFitParams,
    ClassifierCalibrationAdapter,
    adapt_classifier,
)
from moxie.compose import ColumnTable
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain
from moxie.svm import LinearSVC

comptime Array = nm.NDArray[DType.float64]
comptime Labels = nm.NDArray[DType.int64]
comptime Wide = Int64(9007199254740992)


@fieldwise_init
struct FitArguments[E: CalibrationEstimator](CalibrationFitParams):
    comptime Base = Self.E
    var row_factor: List[Float64]
    var factor: Float64

    def select_rows(self, train: List[Int], sample_count: Int) raises -> Self:
        if len(self.row_factor) != sample_count:
            raise Error("expected one row factor per sample")
        var selected = List[Float64](capacity=len(train))
        for row in train:
            selected.append(self.row_factor[row])
        return Self(selected^, self.factor)

    def fit(
        self,
        mut estimator: Self.Base,
        X: Array,
        y: Array,
        sample_weight: Optional[Array],
    ) raises:
        assert_equal(len(self.row_factor), y.size)
        var weighted = Array(nm.Shape(y.size))
        for i in range(y.size):
            var weight = sample_weight.value().item(i) if sample_weight else 1.0
            weighted[nm.Item(i)] = weight * self.row_factor[i] * self.factor
        estimator.fit(X, y, weighted^)


comptime LinearArguments = FitArguments[ClassifierCalibrationAdapter[LinearSVC[]]]


def report(model: CalibratedClassifierCV[LinearArguments.Base], X: Array) raises:
    assert_equal(model.get_classes().tolist(), [-7.0, -2.0])
    var prediction = model.predict(X)
    var probability = model.predict_proba(X)
    for i in range(X.shape[0]):
        print(
            prediction.item(i), probability.item(i, 0), probability.item(i, 1)
        )


def main() raises:
    var X = Array(nm.Shape(24, 2))
    var y = Array(nm.Shape(24))
    var weight_storage = Array(nm.Shape(48))
    var weights = weight_storage.view_with_layout(
        y.shape, nm.NDArrayStrides(-2), 47
    )
    var row_factor = List[Float64]()
    for i in range(y.size):
        var label = i % 2
        X[nm.Item(i, 0)] = Float64(2 * label + i % 7)
        X[nm.Item(i, 1)] = Float64(i % 5)
        y[nm.Item(i)] = Float64(5 * label - 7)
        weights[nm.Item(i)] = Float64(1 + (i * 5) % 11)
        row_factor.append(Float64(1 + (i * 2) % 7))

    var args = LinearArguments(row_factor^, 0.5)
    var names = List[String](["signal", "group"])
    var X32 = X.astype[DType.float32]()
    var table = ColumnTable(X32, names)
    var ensemble = CalibratedClassifierCV(
        adapt_classifier(LinearSVC(random_state=0)),
        cv=3,
        n_jobs=2,
    )
    _ = ensemble.fit(table, y, fit_params=args, sample_weight=weights.copy())
    assert_equal(ensemble.feature_names_in_.value(), names)
    var previous = ensemble.predict_proba(X)
    with assert_raises(contains="expected one row factor per sample"):
        _ = ensemble.fit(X, y, fit_params=LinearArguments([1.0], 0.5))
    assert_equal(ensemble.predict_proba(X).tolist(), previous.tolist())
    assert_equal(ensemble.feature_names_in_.value(), names)
    assert_false(clone(ensemble).__sklearn_is_fitted__())
    _ = ensemble.set_params(n_jobs=1)
    _ = ensemble.fit(X32, y, fit_params=args, sample_weight=weights.copy())
    assert_false(Bool(ensemble.feature_names_in_))
    assert_equal(ensemble.predict_proba(X).tolist(), previous.tolist())
    report(ensemble, X)

    var pooled = CalibratedClassifierCV(
        adapt_classifier(LinearSVC(random_state=0)),
        cv=3,
        ensemble=False,
    )
    _ = pooled.fit(X, y, fit_params=args)
    report(pooled, X)
    _ = pooled.fit(X, y, fit_params=args, sample_weight=weights.copy())
    report(pooled, X)

    check_native_labels(X, weights, args.row_factor, names)


def check_native_labels(
    X: Array, weights: Array, row_factor: List[Float64], names: List[String],
) raises:
    comptime StringBase = GaussianNB[StringDomain]
    comptime NumericBase = GaussianNB[NumericDomain[DType.int64]]
    var X32 = X.astype[DType.float32]()
    var table = ColumnTable(X32, names)
    var strings = List[String]()
    var storage = Labels(nm.Shape(2 * X.shape[0]))
    var labels = storage.view_with_layout(
        nm.Shape(X.shape[0]), nm.NDArrayStrides(-2), storage.size - 1
    )
    var integers = List[Int]()
    for i in range(X.shape[0]):
        strings.append("ant" if i % 2 == 0 else "éland")
        labels[nm.Item(i)] = Wide + Int64(i % 2)
        integers.append(Int(labels[nm.Item(i)]))

    var strings_target = StringTarget(strings^)
    var string_args = FitArguments[ClassifierCalibrationAdapter[StringBase]](
        row_factor.copy(), 0.5
    )
    var string_model = CalibratedStringClassifierCV(StringBase(), cv=3, n_jobs=2)
    _ = string_model.fit(table, strings_target, fit_params=string_args, sample_weight=weights.copy())
    var before = string_model.predict_proba(table)
    var invalid = FitArguments[ClassifierCalibrationAdapter[StringBase]]([1.0], 0.5)
    with assert_raises(contains="expected one row factor per sample"):
        _ = string_model.fit(X, strings_target, fit_params=invalid)
    assert_equal(string_model.feature_names_in_().value(), names)
    assert_equal(string_model.predict_proba(table).tolist(), before.tolist())
    assert_false(clone(string_model).__sklearn_is_fitted__())
    _ = string_model.fit(X32, strings_target, fit_params=string_args, sample_weight=weights.copy())
    assert_false(Bool(string_model.feature_names_in_()))
    assert_equal(string_model.predict_proba(X).tolist(), before.tolist())
    var string_classes = string_model.get_classes()
    var string_predictions = string_model.predict(X)
    print("string", string_classes.get(0), string_classes.get(1))
    for i in range(labels.size):
        print(string_predictions.get(i), before.item(i, 0), before.item(i, 1))

    var numeric_args = FitArguments[ClassifierCalibrationAdapter[NumericBase]](
        row_factor.copy(), 0.5
    )
    var numeric_model = CalibratedNumericClassifierCV(NumericBase(), cv=3, ensemble=False)
    _ = numeric_model.fit(X, labels, fit_params=numeric_args)
    before = numeric_model.predict_proba(X)
    _ = numeric_model.fit(X32, labels, fit_params=numeric_args)
    assert_equal(numeric_model.predict_proba(X).tolist(), before.tolist())
    _ = numeric_model.fit(table, labels, fit_params=numeric_args)
    assert_equal(numeric_model.feature_names_in_().value(), names)
    assert_equal(numeric_model.predict_proba(table).tolist(), before.tolist())
    var numeric_classes = numeric_model.get_classes()
    var numeric_predictions = numeric_model.predict(table)
    print("numeric", numeric_classes.item(0), numeric_classes.item(1))
    for i in range(labels.size):
        print(numeric_predictions.item(i), before.item(i, 0), before.item(i, 1))

    var list_args = FitArguments[ClassifierCalibrationAdapter[GaussianNB[]]](
        row_factor.copy(), 0.5
    )
    var list_model = CalibratedNumericClassifierCV(GaussianNB(), cv=3, ensemble=False)
    _ = list_model.fit(X, integers, fit_params=list_args)
    var list_predictions = list_model.predict(X)
    for i in range(labels.size):
        assert_equal(Int64(list_predictions[i]), numeric_predictions.item(i))
    assert_equal(list_model.get_classes(), [Int(Wide), Int(Wide + 1)])
    assert_equal(list_model.predict_proba(X).tolist(), before.tolist())
