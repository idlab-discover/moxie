# SPDX-License-Identifier: BSD-3-Clause
"""Typed base fit arguments through ensemble folds and pooled refits."""

import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import clone
from moxie.calibration import (
    CalibratedClassifierCV,
    CalibrationFitParams,
    ClassifierCalibrationAdapter,
    adapt_classifier,
)
from moxie.compose import ColumnTable
from moxie.svm import LinearSVC

comptime Array = nm.NDArray[DType.float64]


@fieldwise_init
struct FitArguments(CalibrationFitParams):
    comptime Base = ClassifierCalibrationAdapter[LinearSVC[]]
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


def report(model: CalibratedClassifierCV[FitArguments.Base], X: Array) raises:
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

    var args = FitArguments(row_factor^, 0.5)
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
        _ = ensemble.fit(X, y, fit_params=FitArguments([1.0], 0.5))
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
