# SPDX-License-Identifier: BSD-3-Clause
"""Named dense inputs and archive contracts for native-label calibration."""

import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.base import clone
from moxie.calibration import CalibratedNumericClassifierCV, CalibratedStringClassifierCV
from moxie.calibration_serialization import (
    CalibratedNumericGaussianNBSchema,
    CalibratedStringGaussianNBSchema,
)
from moxie.compose import ColumnTable
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain
from moxie.serialization import dumps, loads

comptime Array = nm.NDArray[DType.float64]
comptime Labels = nm.NDArray[DType.int64]
comptime Wide = Int64(9007199254740992)


def required_names(var names: Optional[List[String]]) raises -> List[String]:
    if not names:
        raise Error("expected fitted feature names")
    return names.take()


def check_string(
    X: Array, names: List[String], weights: Array, training_weights: Array,
) raises:
    comptime Schema = CalibratedStringGaussianNBSchema[]
    var labels = List[String]()
    for i in range(X.shape[0]):
        labels.append("éland" if i % 2 else "ant")
    var y = StringTarget(labels, len(labels), 1)
    var x32 = X.astype[DType.float32]()
    var table = ColumnTable(x32, names)
    var reordered = ColumnTable(x32, [names[1], names[0]])

    var base = GaussianNB[StringDomain]()
    _ = base.set_fit_request(sample_weight=String("training_weight"))
    var model = CalibratedStringClassifierCV(base^, cv=3)
    assert_false(Bool(model.feature_names_in_()))
    with assert_raises(contains="NotFittedError"):
        _ = model.predict_proba(table)

    _ = model.fit(table, y, metadata={
        "sample_weight": weights.copy(),
        "training_weight": training_weights.copy(),
    })
    var returned_names = required_names(model.feature_names_in_())
    assert_equal(returned_names, names)
    returned_names[0] = "changed"
    assert_equal(required_names(model.feature_names_in_()), names)

    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples"):
        _ = model.fit(reordered, StringTarget(["ant", "éland"]))
    assert_equal(required_names(model.feature_names_in_()), names)
    assert_false(Bool(clone(model).feature_names_in_()))

    var restored = Schema.decode(loads(dumps(Schema.encode(model))))
    assert_equal(required_names(restored.feature_names_in_()), names)
    with assert_raises(contains="feature names"):
        _ = restored.predict(reordered)
    with assert_raises(contains="feature names"):
        _ = restored.score(reordered, y)
    var actual = restored.predict(table)
    var prob = restored.predict_proba(table)
    var original_prob = model.predict_proba(X)
    var classes = restored.get_classes()
    assert_equal(restored.score(table, y, weights.copy()), model.score(X, y, weights.copy()))
    print("string", names[0], names[1], classes.get(0), classes.get(1), restored.score(table, y, weights.copy()))
    for i in range(X.shape[0]):
        assert_equal(prob.item(i, 0), original_prob.item(i, 0))
        assert_equal(prob.item(i, 1), original_prob.item(i, 1))
        print(actual.get(i), prob.item(i, 0), prob.item(i, 1))

    _ = model.fit(x32, y)
    assert_false(Bool(model.feature_names_in_()))
    _ = model.fit(reordered, y, weights.copy())
    assert_equal(required_names(model.feature_names_in_()), [names[1], names[0]])


def check_numeric(X: Array, names: List[String], weights: Array) raises:
    comptime Schema = CalibratedNumericGaussianNBSchema[]
    var y = Labels(nm.Shape(X.shape[0]))
    for i in range(y.size):
        y[nm.Item(i)] = Wide + Int64(i % 2)
    var table = ColumnTable(X, names)
    var renamed = ColumnTable(X, ["width", names[1]])
    var base = GaussianNB[NumericDomain[DType.int64]]()
    _ = base.set_fit_request(sample_weight=True)
    var model = CalibratedNumericClassifierCV(base^, cv=3, ensemble=False)
    assert_false(Bool(model.feature_names_in_()))
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(table)

    _ = model.fit(table, y, sample_weight=weights.copy())
    assert_equal(required_names(model.feature_names_in_()), names)
    var invalid = Labels(nm.Shape(y.size, 2))
    with assert_raises(contains="single-column"):
        _ = model.fit(renamed, invalid)
    assert_equal(required_names(model.feature_names_in_()), names)
    assert_false(Bool(clone(model).feature_names_in_()))

    var restored = Schema.decode(loads(dumps(Schema.encode(model))))
    assert_equal(required_names(restored.feature_names_in_()), names)
    with assert_raises(contains="feature names"):
        _ = restored.predict_proba(renamed)
    var actual = restored.predict(table)
    var prob = restored.predict_proba(table)
    var original_prob = model.predict_proba(X)
    var classes = restored.get_classes()
    assert_equal(restored.score(table, y, weights.copy()), model.score(X, y, weights.copy()))
    print("numeric", names[0], names[1], classes.item(0), classes.item(1), restored.score(table, y, weights.copy()))
    for i in range(y.size):
        assert_equal(prob.item(i, 0), original_prob.item(i, 0))
        assert_equal(prob.item(i, 1), original_prob.item(i, 1))
        print(actual.item(i), prob.item(i, 0), prob.item(i, 1))

    _ = model.fit(X, y)
    assert_false(Bool(model.feature_names_in_()))
    _ = model.fit(renamed, y, metadata={"sample_weight": weights.copy()})
    assert_equal(required_names(model.feature_names_in_()), ["width", names[1]])


def main() raises:
    var X = Array(nm.Shape(24, 2))
    var weights = Array(nm.Shape(24))
    var training_weights = Array(nm.Shape(24))
    for i in range(24):
        X[nm.Item(i, 0)] = Float64(2 * (i % 2) + i % 7)
        X[nm.Item(i, 1)] = Float64(i % 5)
        weights[nm.Item(i)] = Float64(1 + (i * 5) % 11)
        training_weights[nm.Item(i)] = Float64(1 + (i * 2) % 7)
    var names = List[String](["masse", "hauteur"])
    check_string(X, names, weights, training_weights)
    check_numeric(X, names, weights)
