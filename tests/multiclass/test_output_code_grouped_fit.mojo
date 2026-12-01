# SPDX-License-Identifier: BSD-3-Clause
"""Exercise OutputCode group routing with a native grouped calibrator."""
import numojo as nm
from moxie.base import clone
from moxie.calibration import CalibratedNumericClassifierCV
from moxie.compose import ColumnTable
from moxie.model_selection import GroupKFold, SplitLabels
from moxie.multiclass import OutputCodeClassifier
from moxie.naive_bayes import GaussianNB, NumericDomain
from moxie.pipeline import Pipeline
from moxie.preprocessing import StandardScaler
from std.testing import assert_equal, assert_false, assert_raises

comptime Features = nm.NDArray[DType.float64]
comptime Labels = nm.NDArray[DType.int64]
comptime Component = CalibratedNumericClassifierCV[
    GaussianNB[NumericDomain[DType.int64]],
]
comptime Model = OutputCodeClassifier[Component]


def emit(name: String, model: Model, X: Features) raises:
    for label in model.get_classes().tolist():
        print(name, "class", label)
    for prediction in model.predict(X).tolist():
        print(name, "predict", prediction)
    for column in range(len(model.estimators_)):
        for row in range(model.code_book_.shape[0]):
            print(name, "book", column, row, model.code_book_.item(row, column))
        ref child = model.estimators_[column]
        if not child.is_constant():
            var proba = child.estimator().predict_proba(X)
            for row in range(X.shape[0]):
                print(name, "proba", column, row, proba.item(row, 1))


def main() raises:
    var X = Features(nm.Shape(36, 2))
    var y = Labels(nm.Shape(36))
    var group_ids = Labels(nm.Shape(36))
    var training_weight = Features(nm.Shape(36))
    var calibration_weight = Features(nm.Shape(36))
    for row in range(36):
        var label = row % 3
        X[nm.Item(row, 0)] = Float64((row * 17) % 29 + 11 * label) / 8
        X[nm.Item(row, 1)] = Float64((row * 11) % 19 + 9 * ((label + 1) % 3)) / 4
        y[nm.Item(row)] = Int64(7 * label - 4)
        group_ids[nm.Item(row)] = Int64(row // 6)
        training_weight[nm.Item(row)] = Float64(1 + row % 7)
        calibration_weight[nm.Item(row)] = Float64(1 + row % 5)

    var gaussian = GaussianNB[NumericDomain[DType.int64]]()
    _ = gaussian.set_fit_request(sample_weight="training_weight")
    var calibrated = CalibratedNumericClassifierCV(gaussian^, cv=GroupKFold(3))
    _ = calibrated.set_fit_request(sample_weight="calibration_weight")
    var model = OutputCodeClassifier(calibrated^, code_size=2, random_state=17, n_jobs=2)
    var groups = {"groups": SplitLabels(group_ids)}
    var weights = {
        "training_weight": training_weight.copy(),
        "calibration_weight": calibration_weight.copy(),
    }

    _ = model.fit(X, y, groups_metadata=groups)
    emit("groups", model, X)

    var empty = Dict[String, Features]()
    var copied = clone(model)
    _ = copied.fit(X, y, groups_metadata=groups, metadata=empty)
    assert_equal(copied.predict(X).tolist(), model.predict(X).tolist())

    var table = ColumnTable(X, ["first", "second"])
    _ = model.fit(table, y, groups_metadata=groups, metadata=weights)
    var expected = model.predict(table).tolist()
    var codebook = model.code_book_.tolist()
    assert_equal(model.feature_names_in_.value(), ["first", "second"])
    emit("joint", model, X)
    assert_false(model.estimator.__sklearn_is_fitted__())

    with assert_raises(contains="unexpected metadata keys"):
        _ = model.fit(X, y, groups_metadata={"unknown": SplitLabels(group_ids)})
    with assert_raises(contains="unexpected metadata keys"):
        _ = model.fit(table, y, groups_metadata=groups, metadata={"unknown": training_weight.copy()})
    with assert_raises(contains="groups must be rank one with matching length"):
        _ = model.fit(
            X, y, groups_metadata={"groups": SplitLabels(nm.zeros[DType.int64](nm.Shape(2)))},
            metadata=weights,
        )
    assert_equal(model.predict(table).tolist(), expected)
    assert_equal(model.code_book_.tolist(), codebook)
    assert_equal(model.feature_names_in_.value(), ["first", "second"])

    _ = copied.fit(table, y, groups_metadata=groups)
    assert_equal(copied.feature_names_in_.value(), ["first", "second"])
    _ = copied.fit(X, y, groups_metadata=groups, metadata=weights)
    assert_false(Bool(copied.feature_names_in_))
    assert_equal(copied.predict(X).tolist(), expected)

    var pipe = Pipeline(StandardScaler(), copied^)
    _ = pipe.transformer.set_fit_request(sample_weight="scaler_weight")
    weights["scaler_weight"] = training_weight.copy()
    _ = pipe.fit(X, y, groups_metadata=groups, metadata=weights)
    emit("pipeline", pipe.estimator, pipe.transformer.transform(X))
