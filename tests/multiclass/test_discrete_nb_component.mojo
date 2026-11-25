"""Lifecycle of a production classifier using the native binary target domain."""

import numojo as nm
from moxie.base import DecisionFunction, IncrementalClassifier, ProbabilityPredictor, clone
from moxie.multiclass import OneVsRestClassifier
from moxie.naive_bayes import MultinomialNB, NumericDomain
from std.testing import assert_equal, assert_false, assert_raises, assert_true


def check_native_target[dtype: DType]() raises:
    comptime Component = MultinomialNB[NumericDomain[DType.int64], dtype]
    comptime Model = OneVsRestClassifier[Component, dtype]
    comptime assert conforms_to(Model, IncrementalClassifier)
    comptime assert conforms_to(Model, ProbabilityPredictor)
    comptime assert not conforms_to(Model, DecisionFunction)

    var X = nm.zeros[dtype](nm.Shape(6, 3))
    var y = nm.zeros[DType.int64](nm.Shape(6))
    for i in range(6):
        var k = i % 3
        X[nm.Item(i, k)] = Scalar[dtype](5 + i)
        y[nm.Item(i)] = Int64(-7 + 5 * k)

    var model = Model(Component(alpha=0.5))
    with assert_raises(contains="NotFittedError"):
        _ = model.predict_proba(X)
    _ = model.fit(X, y)
    assert_equal(model.score(X, y), 1.0)
    assert_equal(model.classes_.item(0), -7)
    assert_equal(model.classes_.item(2), 3)
    assert_equal(len(model.estimators_), 3)
    var proba: nm.NDArray[DType.float64] = model.predict_proba(X)
    assert_equal(proba.shape, nm.Shape(6, 3))
    for i in range(len(model.estimators_)):
        ref fitted = model.estimators_[i].estimator()
        assert_equal(fitted.classes_.item(0), 0)
        assert_equal(fitted.classes_.item(1), 1)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    assert_equal(params.estimator.alpha, 0.5)
    params.estimator.alpha = 2.0
    var softened = fresh.set_params(params).fit(X, y).predict_proba(X)
    assert_true(softened.item(0, 0) < proba.item(0, 0))
    assert_equal(model.predict_proba(X).item(0, 0), proba.item(0, 0))

    var invalid = X.copy()
    invalid[nm.Item(0, 0)] = -1
    with assert_raises(contains="negative"):
        _ = model.fit(invalid, y)
    assert_equal(model.score(X, y), 1.0)

    var fitted_copy = model.estimators_[0].estimator().copy()
    for i in range(y.size):
        y[nm.Item(i)] = y.item(i) + 20
    _ = model.fit(X, y)
    assert_equal(model.score(X, y), 1.0)
    assert_equal(model.predict(X).item(0), 13)
    assert_equal(fitted_copy.predict(X).item(0), 1)


def main() raises:
    check_native_target[DType.float32]()
    check_native_target[DType.float64]()
