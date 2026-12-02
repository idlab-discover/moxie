# SPDX-License-Identifier: BSD-3-Clause
"""Check native calibration tags through the shared provider."""
from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises, assert_true

from moxie.utils.multiclass import StringTarget
from moxie.base import EstimatorTagsProvider, SupervisedEstimator, clone, get_tags
from moxie.calibration import (
    CalibratedClassifierCV,
    CalibratedNumericClassifierCV,
    CalibratedStringClassifierCV,
)
from moxie.naive_bayes import GaussianNB, StringDomain

comptime Array = NDArray[DType.float64]


def report_tags[E: EstimatorTagsProvider](name: String, fitted: Bool, model: E) raises:
    assert_equal(model.__sklearn_is_fitted__(), fitted)
    var snapshot = get_tags(model)
    assert_false(snapshot.input_tags.one_d_array)
    assert_true(snapshot.input_tags.two_d_array)
    assert_false(snapshot._skip_test)
    print(
        name, Int(fitted), Int(snapshot.input_tags.one_d_array),
        Int(snapshot.input_tags.two_d_array), Int(snapshot._skip_test),
    )
    snapshot.input_tags.two_d_array = False
    snapshot._skip_test = True
    assert_true(get_tags(model).input_tags.two_d_array)
    assert_false(get_tags(model)._skip_test)


def check_tags[E: EstimatorTagsProvider & SupervisedEstimator & Deinitable](
    name: String, mut model: E, X: E.Input, y: E.Target,
) raises:
    report_tags(name, False, model)
    _ = model.fit(X, y)
    report_tags(name, True, model)
    var cloned = clone(model)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_true(get_tags(cloned).input_tags.two_d_array)


def main() raises:
    var X = Array(Shape(12, 1))
    var y = Array(Shape(12))
    var numeric = List[Int](capacity=y.size)
    var strings = List[String](capacity=y.size)
    for i in range(y.size):
        var label = i % 2
        X[Item(i, 0)] = Float64(2 * label) + Float64(i) / 10
        y[Item(i)] = Float64(label)
        numeric.append(label)
        strings.append("ant" if label == 0 else "zèbre")

    var default_model = CalibratedClassifierCV(cv=2)
    with assert_raises(contains="expected a nonempty matrix"):
        _ = default_model.fit(X.reshape(Shape(y.size)), y)
    check_tags("default", default_model, X, y)
    var numeric_model = CalibratedNumericClassifierCV(GaussianNB(), cv=2, method="isotonic")
    check_tags("numeric", numeric_model, X, numeric)
    var string_model = CalibratedStringClassifierCV(
        GaussianNB[StringDomain](), cv=2, method="temperature",
    )
    check_tags("string", string_model, X, StringTarget(strings^))
