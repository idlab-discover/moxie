"""Column-target diagnostics with an adapted production classifier."""

from numojo import Item, NDArray, Shape
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import clone
from moxie.multiclass import BinaryAdapter, OneVsOneClassifier
from moxie.naive_bayes import GaussianNB


comptime Model = OneVsOneClassifier[BinaryAdapter[GaussianNB[]]]
comptime Dense = NDArray[DType.float64]


def checkpoint(model: Model, X: Dense, warning_count: Int) raises:
    assert_equal(len(model.fit_warnings), warning_count)
    print(len(model.fit_warnings))
    for warning in model.fit_warnings:
        print(warning.category)
        print(warning.message)
    print(model.classes_.tolist())
    print(model.predict(X).tolist())
    var decisions = model.decision_function(X)
    print(decisions.reshape(Shape(decisions.size)).tolist())
    var binary_classes: List[Int64] = [0, 1]
    for component in model.estimators_:
        assert_equal(component.get_classes().tolist(), binary_classes)
        print(component.estimator.class_count_.tolist())


def main() raises:
    var X = Dense(Shape(9, 2))
    var y = NDArray[DType.int64](Shape(9))
    for i in range(9):
        X[Item(i, 0)] = Float64((i % 3) * 2 + i // 3)
        X[Item(i, 1)] = Float64((i * 5) % 7)
        y[Item(i)] = Int64(-7 + 5 * (i % 3))
    var column = y.reshape(Shape(9, 1))
    var model = Model(BinaryAdapter(GaussianNB()))
    assert_equal(len(model.fit_warnings), 0)
    _ = model.fit(X, column)
    checkpoint(model, X, 1)
    var predicted = model.predict(X)
    var fresh = clone(model)
    assert_equal(len(fresh.fit_warnings), 0)
    assert_false(fresh.__sklearn_is_fitted__())

    var invalid = nm.zeros[DType.int64](Shape(9))
    with assert_raises(contains="only one class"):
        _ = model.fit(X, invalid)
    assert_equal(len(model.fit_warnings), 1)
    assert_equal(model.predict(X).tolist(), predicted.tolist())
    _ = model.fit(X, y)
    checkpoint(model, X, 0)

    _ = fresh.partial_fit(X, column, classes=model.classes_.copy())
    checkpoint(fresh, X, 1)
    with assert_raises(contains="subset of classes"):
        _ = fresh.partial_fit(X, invalid)
    assert_equal(len(fresh.fit_warnings), 1)
    _ = fresh.partial_fit(X, y)
    checkpoint(fresh, X, 0)
