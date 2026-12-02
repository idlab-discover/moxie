from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from numojo import Item, NDArray, Shape, Strides, zeros
from moxie.base import WeightedUnsupervisedEstimator, clone
from moxie.compose import ColumnTable
from moxie.ensemble import (
    IsolationForest,
    IsolationDetector,
    IsolationMaxSamples,
)


def _scores[
    E: IsolationDetector
](model: E, X: E.Input) raises -> E.SampleScores:
    return model.score_samples(X)


def test_one_sample_boundary_and_clone() raises:
    var X = zeros[DType.float32](Shape(1, 2))
    var model = IsolationForest[DType.float32](n_estimators=3, random_state=0)
    with assert_raises():
        _ = model.predict(X)
    var labels = model.fit_predict(X)
    assert_equal(labels[Item(0)], 1)
    assert_equal(_scores(model, X)[Item(0)], -0.5)
    assert_equal(model.decision_function(X)[Item(0)], 0.0)
    assert_equal(model.max_samples_, 1)
    assert_equal(len(model), 3)
    assert_equal(model[0].get_n_leaves(), 1)
    assert_equal(model[-1].get_n_leaves(), 1)
    with assert_raises(contains="IndexError"):
        _ = model[3].get_n_leaves()
    var config = clone(model)
    assert_equal(config.get_params().n_estimators, 3)
    assert_true(not config.__sklearn_is_fitted__())


def test_refit_and_validation() raises:
    var X = zeros[DType.float64](Shape(8, 2))
    var model = IsolationForest(n_estimators=3, random_state=3)
    _ = model.fit(X)
    var original = model.score_samples(X)
    _ = model.fit(X)
    assert_equal(model.score_samples(X)[Item(0)], original[Item(0)])
    with assert_raises():
        _ = model.score_samples(zeros[DType.float64](Shape(8, 3)))
    with assert_raises():
        _ = model.fit(zeros[DType.float64](Shape(0, 2)))
    with assert_raises():
        _ = model.fit(X, sample_weight=zeros[DType.float64](Shape(4)))
    var infinite = X.copy()
    infinite[Item(0, 1)] = Float64("inf")
    with assert_raises(contains="infinite features"):
        _ = model.score_samples(infinite)
    _ = model.set_params(max_samples=IsolationMaxSamples(0.01))
    with assert_raises():
        _ = model.fit(X)
    assert_equal(len(model), 3)
    assert_equal(model.score_samples(X)[Item(0)], original[Item(0)])


def test_named_float64_strided_input() raises:
    var storage = NDArray[DType.float64](Shape(16, 4))
    for i in range(storage.size):
        storage.unsafe_set(i, Float64((i * 7) % 31))
    var X = storage.view_with_layout(Shape(16, 2), Strides(4, 2), 1)
    var model = IsolationForest(n_estimators=4, random_state=12, max_features=1)
    var table = ColumnTable(X, ["first", "second"])
    _ = model.fit(table)
    var names: List[String] = ["first", "second"]
    assert_equal(model.feature_names_in_.value(), names)
    var named_scores = model.score_samples(table)
    var dense_scores = model.score_samples(X)
    for i in range(16):
        assert_equal(named_scores[Item(i)], dense_scores[Item(i)])
    var reordered = ColumnTable(X, ["second", "first"])
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.predict(reordered)
    _ = model.fit(X)
    assert_true(not model.feature_names_in_)


def _fit_weighted[
    E: WeightedUnsupervisedEstimator
](mut model: E, X: E.Input, weights: E.FitWeight,) raises:
    _ = model.fit(X, sample_weight=weights)


def test_weighted_fit_through_shared_trait() raises:
    var X = zeros[DType.float64](Shape(6, 2))
    var weights = zeros[DType.float64](Shape(6))
    weights[Item(3)] = 1.0
    var model = IsolationForest(n_estimators=4, bootstrap=True, random_state=7)
    _fit_weighted(model, X, weights)
    for rows in model.estimators_samples_():
        for i in range(rows.size):
            assert_equal(rows[Item(i)], 3)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
