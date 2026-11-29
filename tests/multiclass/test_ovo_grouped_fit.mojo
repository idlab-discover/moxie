# SPDX-License-Identifier: BSD-3-Clause
"""Exercise typed OvO group routing with a production calibration component."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises
from moxie.base import clone
from moxie.calibration import CalibratedNumericClassifierCV
from moxie.compose import ColumnTable
from moxie.model_selection import GroupKFold, SplitLabels
from moxie.multiclass import OneVsOneClassifier
from moxie.naive_bayes import GaussianNB, NumericDomain
from moxie.pipeline import Pipeline
from moxie.preprocessing import StandardScaler

comptime Array = nm.NDArray[DType.float64]
comptime Labels = nm.NDArray[DType.int64]


def emit(name: String, prediction: Labels, decisions: Array) raises:
    for i in range(decisions.shape[0]):
        print(name, prediction.item(i), decisions.item(i, 0),
              decisions.item(i, 1), decisions.item(i, 2))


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
    var model = OneVsOneClassifier(calibrated^, n_jobs=2)
    var groups = {"groups": SplitLabels(group_ids)}
    var weights = {
        "training_weight": train_weight.copy(),
        "calibration_weight": calibration_weight.copy(),
    }

    with assert_raises(contains="NotFittedError"):
        _ = model.decision_function(X)
    _ = model.fit(X, y, groups_metadata=groups)
    assert_equal(model.classes_.tolist(), [Int64(-4), Int64(3), Int64(10)])
    var unweighted = model.decision_function(X)
    emit("groups", model.predict(X), unweighted)

    _ = model.fit(X, y, groups_metadata=groups, metadata=weights)
    var expected = model.decision_function(X)
    emit("joint", model.predict(X), expected)
    for pair in range(len(model.estimators_)):
        var probabilities = model.estimators_[pair].predict_proba(X)
        for row in range(X.shape[0]):
            print("pair", pair, row, probabilities.item(row, 0), probabilities.item(row, 1))
    assert_equal(len(model.estimators_), 3)
    var copied = clone(model)
    assert_false(copied.__sklearn_is_fitted__())
    _ = copied.set_params(n_jobs=Optional[Int](1))
    _ = copied.fit(X, y, groups_metadata=groups, metadata=weights)
    assert_equal(copied.decision_function(X).tolist(), expected.tolist())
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
    assert_equal(model.decision_function(X).tolist(), expected.tolist())

    var table = ColumnTable(X, ["first", "second"])
    _ = copied.fit(table, y, groups_metadata=groups, metadata=weights)
    assert_equal(copied.feature_names_in_.value(), ["first", "second"])
    assert_equal(copied.decision_function(table).tolist(), expected.tolist())
    _ = copied.fit(table, y, groups_metadata=groups)
    assert_equal(copied.feature_names_in_.value(), ["first", "second"])

    # Equal-sized pairs can also consume a pre-aligned group vector.
    var pair_groups = Labels(nm.Shape(24))
    for i in range(24):
        pair_groups[nm.Item(i)] = Int64(i // 4)
    _ = copied.fit(X, y, groups_metadata={"groups": SplitLabels(pair_groups)})
    assert_false(Bool(copied.feature_names_in_))
    assert_equal(copied.decision_function(X).tolist(), unweighted.tolist())

    var string_groups = List[String]()
    for i in range(36):
        string_groups.append(String("fold-", i // 6))
    _ = copied.fit(X, y, groups_metadata={"groups": SplitLabels(string_groups)})
    assert_equal(copied.decision_function(X).tolist(), unweighted.tolist())

    var pipe = Pipeline(StandardScaler(), copied^)
    _ = pipe.transformer.set_fit_request(sample_weight="scaler_weight")
    weights["scaler_weight"] = train_weight.copy()
    _ = pipe.fit(X, y, groups_metadata=groups, metadata=weights)
    emit("pipeline", pipe.predict(X), pipe.decision_function(X))
