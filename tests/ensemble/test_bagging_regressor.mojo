from std.utils import Variant
from std.testing import TestSuite, assert_equal, assert_false, assert_raises, assert_true

from numojo import Item, Shape, Strides, zeros
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.ensemble import BaggingRegressor
from moxie.ensemble._sampling import MaxSamples
from moxie.neighbors import KNeighborsRegressor
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler


def test_fit_and_clone() raises:
    var X = zeros[DType.float64](Shape(24, 2))
    var y = zeros[DType.float64](Shape(24, 1))
    for i in range(24):
        X[Item(i, 0)] = Float64(i)
        X[Item(i, 1)] = Float64(i % 5)
        y[Item(i, 0)] = Float64(i * i)
    var model = BaggingRegressor(n_estimators=3, random_state=13)
    with assert_raises(contains="NotFittedError: This BaggingRegressor instance is not fitted yet."):
        _ = model.predict(X)
    with assert_raises(contains="NotFittedError: This BaggingRegressor instance is not fitted yet."):
        _ = model.estimators_samples_()
    var named = ColumnTable(X, ["first", "second"])
    var renamed = ColumnTable(X, ["second", "first"])
    _ = model.fit(named, y)
    assert_equal(model.predict(X).ndim, 1)
    assert_equal(len(model), 3)
    assert_equal(model[-1].n_features_in_, 2)
    assert_equal(model.feature_names_in_.value()[0], "first")
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.predict(renamed)
    var fitted_copy = model.copy()
    var unfitted = clone(model)
    assert_false(unfitted.__sklearn_is_fitted__())
    assert_equal(unfitted.get_params().n_estimators, 3)
    assert_equal(fitted_copy.predict(named)[Item(5)], model.predict(X)[Item(5)])
    _ = model.set_params(n_estimators=2, max_features=Variant[Int, Float64](1)).fit(X, y)
    assert_equal(len(model), 2)
    assert_false(Bool(model.feature_names_in_))
    assert_equal(model[0].n_features_in_, 1)
    assert_equal(len(fitted_copy), 3)


def test_validation_preserves_fitted_members() raises:
    var X = zeros[DType.float64](Shape(12, 2))
    var y = zeros[DType.float64](Shape(12))
    var model = BaggingRegressor(n_estimators=2, random_state=23, warm_start=True)
    _ = model.fit(X, y).fit(X, y)
    assert_equal(len(model), 2)
    assert_equal(len(model.warnings_), 1)
    _ = model.set_params(n_estimators=1)
    with assert_raises(contains="warm_start"):
        _ = model.fit(X, y)
    _ = model.set_params(n_estimators=3, oob_score=True)
    with assert_raises(contains="warm_start=False"):
        _ = model.fit(X, y)
    _ = model.set_params(warm_start=False, bootstrap=False)
    with assert_raises(contains="OOB requires bootstrap"):
        _ = model.fit(X, y)
    _ = model.set_params(oob_score=False, max_samples=MaxSamples(13))
    with assert_raises(contains="max_samples"):
        _ = model.fit(X, y)
    _ = model.set_params(max_samples=MaxSamples(12), max_features=Variant[Int, Float64](3))
    with assert_raises(contains="max_features"):
        _ = model.fit(X, y)
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: [12, 11]"):
        _ = model.fit(X, zeros[DType.float64](Shape(11)))
    with assert_raises(contains="ValueError: X has 3 features, but BaggingRegressor is expecting 2 features as input."):
        _ = model.predict(zeros[DType.float64](Shape(2, 3)))
    assert_equal(len(model), 2)
    assert_equal(model.predict(X)[Item(1)], 0.0)


def test_float32_strided_pipeline() raises:
    var backing = zeros[DType.float32](Shape(20, 4))
    var y = zeros[DType.float64](Shape(20))
    for i in range(20):
        backing[Item(i, 3)] = Float32(i)
        backing[Item(i, 1)] = Float32(i % 7)
        y[Item(i)] = Float64(i)
    var X = backing.view_with_layout(Shape(20, 2), Strides(4, -2), 3)
    var model = BaggingRegressor[DType.float32](
        n_estimators=3, random_state=9, max_features=1,
    )
    _ = model.fit(X, y)
    assert_equal(model.predict(X).size, 20)
    var pipe = make_pipeline(StandardScaler[DType.float32](), model^)
    _ = pipe.fit(X, y)
    assert_equal(pipe.predict(X).size, 20)
    assert_true(pipe.score(X, y) > 0.2)


def test_row_sampling_for_unweighted_member() raises:
    var X = zeros[DType.float64](Shape(12, 2))
    var y = zeros[DType.float64](Shape(12))
    var weights = zeros[DType.float64](Shape(12))
    for row in range(12):
        X[Item(row, 0)] = Float64(row)
        X[Item(row, 1)] = Float64(row * row)
        y[Item(row)] = Float64(row + 1)
    weights[Item(4)] = 1
    var model = BaggingRegressor(
        KNeighborsRegressor(n_neighbors=1, algorithm="brute"),
        n_estimators=2, random_state=13, max_samples=5, max_features=1,
    )
    _ = model.fit(X, y, sample_weight=weights)
    weights[Item(4)] = 0
    weights[Item(5)] = 1
    assert_equal(model[0].n_samples_fit_, 5)
    assert_equal(model[0].n_features_in_, 1)
    assert_equal(model.estimators_samples_()[0][Item(4)], 4)
    assert_equal(model.predict(X)[Item(11)], 5.0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
