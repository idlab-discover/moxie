"""Lifecycle of a production classifier using the native binary target domain."""

import numojo as nm
from numojo import NDArray, Shape, Item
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
    check_metadata[DType.float32]()
    check_metadata[DType.float64]()


def check_metadata[dtype: DType]() raises:
    comptime Component = MultinomialNB[NumericDomain[DType.int64], dtype]
    comptime Model = OneVsRestClassifier[Component, dtype]
    var X = nm.zeros[dtype](Shape(6, 3))
    var y = nm.zeros[DType.int64](Shape(6))
    var indicators = nm.zeros[DType.int64](Shape(6, 3))
    for i in range(6):
        var k = i % 3
        X[Item(i, k)] = Scalar[dtype](5 + i)
        X[Item(i, (k + 1) % 3)] = 1
        y[Item(i)] = Int64(-7 + 5 * k)
        indicators[Item(i, k)] = 1
        indicators[Item(i, 2)] = 1

    var model = Model(Component(alpha=0.5), n_jobs=2)
    var weights: List[Float64] = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
    var standard = Dict[String, List[Float64]]()
    standard["sample_weight"] = weights.copy()
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.fit(X, y, metadata=standard)
    assert_false(model.__sklearn_is_fitted__())

    var empty = Dict[String, List[Float64]]()
    var unweighted = model.fit(X, y, metadata=empty).predict_proba(X)
    _ = model.estimator.set_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = model.fit(X, y, metadata=standard)
    assert_equal(model.predict_proba(X).item(0, 0), unweighted.item(0, 0))

    _ = model.estimator.set_fit_request(sample_weight=True)
    var weighted = model.fit(X, y, metadata=standard).predict_proba(X)
    assert_true(weighted.item(0, 0) != unweighted.item(0, 0))
    var aliased_weights = Dict[String, List[Float64]]()
    aliased_weights["training"] = weights^
    _ = model.estimator.set_fit_request(sample_weight=String("training"))
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    with assert_raises(contains="unexpected metadata"):
        _ = fresh.fit(X, y, metadata=standard)
    var aliased = fresh.fit(X, y, metadata=aliased_weights).predict_proba(X)
    assert_equal(weighted.item(0, 0), aliased.item(0, 0))

    var bad = aliased_weights.copy()
    bad["sample_weight"] = [1.0]
    with assert_raises(contains="unexpected metadata"):
        _ = fresh.fit(X, y, metadata=bad)
    bad = Dict[String, List[Float64]]()
    bad["training"] = [1.0, 2.0]
    with assert_raises(contains="sample_weight"):
        _ = fresh.fit(X, y, metadata=bad)
    assert_equal(fresh.predict_proba(X).item(0, 0), aliased.item(0, 0))

    print(dtype, "multiclass")
    print_result(fresh, X)
    _ = fresh.fit(X, indicators, metadata=aliased_weights)
    assert_true(fresh.multilabel_())
    assert_true(fresh.estimators_[2].is_constant())
    print(dtype, "multilabel")
    print_result(fresh, X)

    # Incremental routing uses its own request, independent of ordinary fit.
    var online = clone(fresh)
    var classes = nm.zeros[DType.int64](Shape(3))
    for k in range(3):
        classes[Item(k)] = y.item(2 - k)
    var X_first = nm.zeros[dtype](Shape(2, 3))
    var y_first = nm.zeros[DType.int64](Shape(2))
    var X_next = nm.zeros[dtype](Shape(4, 3))
    var y_next = nm.zeros[DType.int64](Shape(4))
    for i in range(6):
        if i < 2:
            y_first[Item(i)] = y.item(i)
            for f in range(3):
                X_first[Item(i, f)] = X.item(i, f)
        else:
            y_next[Item(i - 2)] = y.item(i)
            for f in range(3):
                X_next[Item(i - 2, f)] = X.item(i, f)

    var first_weights = Dict[String, List[Float64]]()
    first_weights["sample_weight"] = [1.0, 2.0]
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = online.partial_fit(X_first, y_first, classes.copy(), metadata=first_weights)
    assert_false(online.__sklearn_is_fitted__())
    _ = online.estimator.set_partial_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = online.partial_fit(X_first, y_first, classes.copy(), metadata=first_weights)
    _ = online.estimator.set_partial_fit_request(sample_weight=True)
    online = clone(online)
    _ = online.partial_fit(X_first, y_first, classes.copy(), metadata=first_weights)
    print(dtype, "incremental-first")
    print_result(online, X)

    var before = online.predict_proba(X)
    bad = Dict[String, List[Float64]]()
    bad["sample_weight"] = [1.0]
    with assert_raises(contains="sample_weight"):
        _ = online.partial_fit(X_next, y_next, metadata=bad)
    assert_equal(online.predict_proba(X).item(0, 0), before.item(0, 0))
    assert_equal(online.estimators_[0].estimator().class_count_.item(1), 1.0)
    assert_equal(online.estimators_[2].estimator().class_count_.item(1), 0.0)

    _ = online.estimator.set_partial_fit_request(sample_weight=String("batch"))
    var next_weights = Dict[String, List[Float64]]()
    next_weights["batch"] = [4.0, 3.0, 5.0, 8.0]
    with assert_raises(contains="unexpected metadata"):
        _ = online.partial_fit(X_next, y_next, metadata=first_weights)
    _ = online.partial_fit(X_next, y_next, metadata=next_weights)
    print(dtype, "incremental-next")
    print_result(online, X)

    _ = online.partial_fit(X_next, y_next, metadata=empty)
    print(dtype, "incremental-unweighted")
    print_result(online, X)

    for i in range(6):
        indicators[Item(i, 2)] = Int64(i % 3 == 2)
    _ = online.fit(X, indicators)
    var indicator_weights = Dict[String, List[Float64]]()
    indicator_weights["batch"] = aliased_weights["training"].copy()
    _ = online.partial_fit(X, indicators, metadata=indicator_weights)
    assert_true(online.multilabel_())
    print(dtype, "incremental-multilabel")
    print_result(online, X)


def print_result[dtype: DType](
    model: OneVsRestClassifier[MultinomialNB[NumericDomain[DType.int64], dtype], dtype],
    X: NDArray[dtype],
) raises:
    var predictions = model.predict(X)
    var probas = model.predict_proba(X)
    for k in range(model.n_classes_()):
        print(model.classes_.item(k), end=" ")
    print()
    for i in range(predictions.size):
        if predictions.ndim == 1:
            print(predictions.item(i), end=" ")
        else:
            print(predictions.item(i // predictions.shape[1], i % predictions.shape[1]), end=" ")
    print()
    for i in range(probas.shape[0]):
        for k in range(probas.shape[1]):
            print(probas.item(i, k), end=" ")
    print()
    for k in range(len(model.estimators_)):
        if not model.estimators_[k].is_constant():
            ref component = model.estimators_[k].estimator()
            print(component.class_count_.item(0), component.class_count_.item(1), end=" ")
    print()
