"""Constant-target diagnostics with an adapted production classifier."""

from numojo import Item, NDArray, Shape
import numojo as nm
from std.math import nan
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import clone
from moxie.multiclass import BinaryAdapter, OneVsRestClassifier, StringLabels, StringTarget
from moxie.naive_bayes import GaussianNB
from moxie.warnings import FitWarning


def print_warnings(warnings: List[FitWarning]):
    print(len(warnings))
    for warning in warnings:
        print(warning.category)
        print(warning.message)


def main() raises:
    var X = NDArray[DType.float64](Shape(6, 2))
    var indicators = nm.zeros[DType.int64](Shape(6, 4))
    var labels = NDArray[DType.int64](Shape(6))
    for i in range(6):
        X[Item(i, 0)] = Float64(i)
        X[Item(i, 1)] = Float64((i * 3) % 5)
        indicators[Item(i, 0)] = 1
        indicators[Item(i, 2)] = Int64(i % 2)
        indicators[Item(i, 3)] = 1
        labels[Item(i)] = Int64(-7 + 5 * (i % 2))

    var model = OneVsRestClassifier(BinaryAdapter(GaussianNB()), n_jobs=2)
    assert_equal(len(model.fit_warnings), 0)
    _ = model.fit(X, indicators)
    var predicted = model.predict(X).reshape(Shape(24))
    print_warnings(model.fit_warnings)
    print(model.classes_.tolist())
    print(predicted.tolist())
    print(model.predict_proba(X).reshape(Shape(24)).tolist())
    var binary_classes: List[Int64] = [0, 1]
    assert_equal(model.estimators_[2].estimator().get_classes().tolist(), binary_classes)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(len(fresh.fit_warnings), 0)
    var bad_X = X.copy()
    bad_X[Item(0, 0)] = nan[DType.float64]()
    with assert_raises():
        _ = model.fit(bad_X, indicators)
    assert_equal(len(model.fit_warnings), 3)
    assert_equal(model.fit_warnings[1].message, "Label not 1 is present in all training examples.")
    assert_equal(model.predict(X).reshape(Shape(24)).tolist(), predicted.tolist())
    with assert_raises(contains="constant component"):
        _ = model.partial_fit(X, indicators)
    assert_equal(len(model.fit_warnings), 3)

    _ = model.fit(X, labels)
    print_warnings(model.fit_warnings)
    _ = fresh.partial_fit(X, labels, classes=model.classes_.copy())
    assert_equal(len(fresh.fit_warnings), 0)
    _ = model.fit(X, nm.full[DType.int64](Shape(6, 1), -7))
    print_warnings(model.fit_warnings)

    comptime Child = BinaryAdapter[GaussianNB[]]
    var floats = OneVsRestClassifier[Child, label=DType.float32](BinaryAdapter(GaussianNB()))
    _ = floats.fit(X, nm.full[DType.float32](Shape(6), -7.0))
    print_warnings(floats.fit_warnings)
    _ = floats.fit(X, indicators.astype[DType.float32]())
    print_warnings(floats.fit_warnings)

    var strings = OneVsRestClassifier[Child, kind=StringLabels](BinaryAdapter(GaussianNB()))
    var names = StringTarget(["é", "é", "é", "é", "é", "é"])
    _ = strings.fit(X, names)
    print_warnings(strings.fit_warnings)
