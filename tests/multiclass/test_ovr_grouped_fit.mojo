# SPDX-License-Identifier: BSD-3-Clause
"""Exercise typed OvR group routing with a production calibration component."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises
from moxie.base import clone
from moxie.calibration import CalibratedNumericClassifierCV
from moxie.compose import ColumnTable
from moxie.model_selection import GroupKFold, SplitLabels
from moxie.multiclass import OneVsRestClassifier
from moxie.naive_bayes import GaussianNB, NumericDomain
from moxie.pipeline import Pipeline
from moxie.preprocessing import StandardScaler

comptime Array = nm.NDArray[DType.float64]
comptime Labels = nm.NDArray[DType.int64]


def emit(name: String, prediction: Labels, probabilities: Array) raises:
    for i in range(probabilities.shape[0]):
        print(name, prediction.item(i), probabilities.item(i, 0),
              probabilities.item(i, 1), probabilities.item(i, 2))


def main() raises:
    var X = Array(nm.Shape(36, 2))
    var y = Labels(nm.Shape(36))
    var group_ids = Labels(nm.Shape(36))
    var train_weight = Array(nm.Shape(36))
    var calibration_weight = Array(nm.Shape(36))
    for i in range(36):
        var label = i % 3
        X[nm.Item(i, 0)] = Float64((i * 17) % 29 + 11 * label) / 8
        X[nm.Item(i, 1)] = Float64((i * 11) % 19 + 9 * ((label + 1) % 3)) / 4
        y[nm.Item(i)] = Int64(7 * label - 4)
        group_ids[nm.Item(i)] = Int64(i // 6)
        train_weight[nm.Item(i)] = Float64(1 + i % 7)
        calibration_weight[nm.Item(i)] = Float64(1 + i % 5)

    var gaussian = GaussianNB[NumericDomain[DType.int64]]()
    _ = gaussian.set_fit_request(sample_weight="training_weight")
    var calibrated = CalibratedNumericClassifierCV(gaussian^, cv=GroupKFold(3))
    _ = calibrated.set_fit_request(sample_weight="calibration_weight")
    var model = OneVsRestClassifier(calibrated^, n_jobs=2)
    var groups = {"groups": SplitLabels(group_ids)}
    var weights = {
        "training_weight": train_weight.copy(),
        "calibration_weight": calibration_weight.copy(),
    }

    with assert_raises(contains="NotFittedError"):
        _ = model.predict_proba(X)
    _ = model.fit(X, y, groups_metadata=groups)
    assert_equal(model.classes_.tolist(), [Int64(-4), Int64(3), Int64(10)])
    emit("groups", model.predict(X), model.predict_proba(X))

    _ = model.fit(X, y, groups_metadata=groups, metadata=weights)
    var expected = model.predict_proba(X)
    emit("joint", model.predict(X), expected)
    var copied = clone(model)
    assert_false(copied.__sklearn_is_fitted__())
    _ = copied.fit(X, y, groups_metadata=groups, metadata=weights)
    assert_equal(copied.predict_proba(X).tolist(), expected.tolist())
    assert_false(model.estimator.__sklearn_is_fitted__())

    with assert_raises(contains="unexpected metadata keys"):
        _ = model.fit(X, y, groups_metadata={"unknown": SplitLabels(group_ids)}, metadata=weights)
    with assert_raises(contains="unexpected metadata keys"):
        _ = model.fit(X, y, groups_metadata=groups, metadata={"unknown": train_weight.copy()})
    with assert_raises(contains="groups must be rank one with matching length"):
        _ = model.fit(
            X, y, groups_metadata={"groups": SplitLabels(nm.zeros[DType.int64](nm.Shape(2)))},
            metadata=weights,
        )
    assert_equal(model.predict_proba(X).tolist(), expected.tolist())

    var table = ColumnTable(X, ["first", "second"])
    _ = copied.fit(table, y, groups_metadata=groups, metadata=weights)
    assert_equal(copied.feature_names_in_.value(), ["first", "second"])
    assert_equal(copied.predict_proba(table).tolist(), expected.tolist())
    _ = copied.fit(table, y, groups_metadata=groups)
    assert_equal(copied.feature_names_in_.value(), ["first", "second"])

    var indicators = nm.zeros[DType.int64](nm.Shape(36, 3))
    for row in range(36):
        if row % 3 < 2:
            indicators[nm.Item(row, row % 3)] = 1
    _ = copied.fit(X, indicators, groups_metadata=groups, metadata=weights)
    assert_false(Bool(copied.feature_names_in_))
    var multilabel = copied.predict_proba(X)
    assert_equal(multilabel.shape[1], 3)
    assert_equal(len(copied.fit_warnings), 1)
    for row in range(36):
        assert_equal(multilabel.item(row, 2), 0.0)
    for column in range(2):
        var binary_expected = model.estimators_[column].estimator().predict_proba(X)
        for row in range(36):
            assert_equal(multilabel.item(row, column), binary_expected.item(row, 1))

    var pipe = Pipeline(StandardScaler(), copied^)
    _ = pipe.transformer.set_fit_request(sample_weight="scaler_weight")
    weights["scaler_weight"] = train_weight.copy()
    _ = pipe.fit(X, y, groups_metadata=groups, metadata=weights)
    emit("pipeline", pipe.predict(X), pipe.predict_proba(X))
