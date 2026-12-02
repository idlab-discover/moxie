from std.math import inf, nan
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)
from numojo import NDArray, Shape, Strides, ones, zeros
from moxie.utils._random import RandomState, seed_global_random_state
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.ensemble import AdaBoostRegressor
from moxie.linear_model import LinearRegression
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler


def test_perfect_fit_and_refit() raises:
    var X = zeros[DType.float64](Shape(8, 2))
    var y = ones[DType.float64](Shape(8))
    var model = AdaBoostRegressor(random_state=17)
    with assert_raises(contains="NotFittedError: This AdaBoostRegressor instance is not fitted yet."):
        _ = model.predict(X)
    _ = model.fit(X, y)
    assert_equal(len(model), 1)
    assert_equal(model.n_features_in_, 2)
    assert_equal(model.estimator_weights_.size, 50)
    assert_equal(model.estimator_weights_.item(0), 1.0)
    assert_equal(model.estimator_errors_.item(0), 0.0)
    assert_equal(model.estimator_errors_.item(1), 1.0)
    assert_equal(model[-1].get_params().max_depth.value(), 3)
    assert_equal(model.predict(X).item(0), 1.0)
    var stages = model.staged_predict(X)
    assert_equal(stages[0].item(0), 1.0)
    assert_equal(model.staged_score(X, y)[0], 1.0)
    var fresh = clone(model)
    with assert_raises(contains="NotFittedError: This AdaBoostRegressor instance is not fitted yet."):
        _ = fresh.predict(X)
    _ = model.set_params(n_estimators=2, loss="square")
    _ = model.fit(X, y.reshape(Shape(8, 1)))
    assert_equal(model.estimator_weights_.size, 2)
    assert_equal(model.predict(X).item(0), 1.0)


def test_failed_refits_preserve_state() raises:
    var X = zeros[DType.float64](Shape(8, 2))
    var y = ones[DType.float64](Shape(8))
    var model = AdaBoostRegressor(random_state=17)
    _ = model.fit(X, y)
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: [8, 0]"):
        _ = model.fit(X, zeros[DType.float64](Shape(0)))
    with assert_raises(contains="single target"):
        _ = model.fit(X, zeros[DType.float64](Shape(8, 2)))
    with assert_raises(contains="positive sum"):
        _ = model.fit(X, y, sample_weight=zeros[DType.float64](Shape(8)))
    var weights = ones[DType.float64](Shape(8))
    weights.unsafe_set(0, -1.0)
    with assert_raises(contains="nonnegative"):
        _ = model.fit(X, y, sample_weight=weights)
    weights.unsafe_set(0, nan[DType.float64]())
    with assert_raises(contains="NaN or infinity"):
        _ = model.fit(X, y, sample_weight=weights)
    var invalid = X.copy()
    invalid.unsafe_set(0, inf[DType.float64]())
    with assert_raises(contains="finite"):
        _ = model.fit(invalid, y)
    with assert_raises(contains="ValueError: X has 1 features, but AdaBoostRegressor is expecting 2 features as input."):
        _ = model.predict(zeros[DType.float64](Shape(8, 1)))
    with assert_raises(contains="IndexError"):
        _ = model[1]
    _ = model.set_params(loss="undefined")
    with assert_raises(contains="loss must"):
        _ = model.fit(X, y)
    _ = model.set_params(loss="linear", learning_rate=0.0)
    with assert_raises(contains="positive and finite"):
        _ = model.fit(X, y)
    assert_equal(model.predict(X).item(0), 1.0)


def test_named_float32_and_strided_bootstrap() raises:
    var X = NDArray[DType.float32](Shape(24, 1))
    var y = NDArray[DType.float64](Shape(24))
    for row in range(24):
        X.unsafe_set(row, Float32(row))
        y.unsafe_set(row, Float64(row >= 12))
    var table = ColumnTable(X, ["feature"])
    var renamed = ColumnTable(X, ["renamed"])
    var model = AdaBoostRegressor[DType.float32](random_state=17)
    var weights = ones[DType.float64](Shape(24))
    weights.unsafe_set(0, 0.0)
    _ = model.fit(table, y, sample_weight=weights)
    assert_equal(model.feature_names_in_.value()[0], "feature")
    assert_equal(model.staged_score(table, y)[0], 1.0)
    var named_copy = model.copy()
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.predict(renamed)
    assert_false(Bool(clone(model).feature_names_in_))

    var reversed_X = X.view_with_layout(Shape(24, 1), Strides(-1, 1), 23)
    var reversed_y = y.view_with_layout(Shape(24), Strides(-1), 23)
    var reversed_weights = weights.view_with_layout(Shape(24), Strides(-1), 23)
    var rng = RandomState(17)
    _ = model.fit_with_random_state(
        reversed_X,
        reversed_y,
        rng,
        sample_weight=reversed_weights,
    )
    assert_false(Bool(model.feature_names_in_))
    assert_equal(model.predict(reversed_X).item(0), 1.0)
    assert_equal(model.predict(reversed_X).item(23), 0.0)
    assert_equal(model.score(X, y), 1.0)
    assert_equal(weights.item(0), 0.0)
    assert_equal(weights.item(1), 1.0)
    assert_equal(named_copy.feature_names_in_.value()[0], "feature")

    seed_global_random_state(17)
    var global_model = AdaBoostRegressor[DType.float32]()
    _ = global_model.fit(table, y, sample_weight=weights)
    assert_equal(
        global_model[0].get_params().random_state,
        named_copy[0].get_params().random_state,
    )
    assert_equal(
        global_model.predict(table).item(0), named_copy.predict(table).item(0)
    )


def test_custom_regressor_pipeline() raises:
    var X = NDArray[DType.float64](Shape(24, 1))
    var y = NDArray[DType.float64](Shape(24))
    for row in range(24):
        X.unsafe_set(row, Float64(row))
        y.unsafe_set(row, 2.0 * Float64(row) + 1.0)
    var model = AdaBoostRegressor(
        LinearRegression(), n_estimators=4, random_state=11
    )
    var pipeline = make_pipeline(StandardScaler(), model^)
    _ = pipeline.fit(X, y)
    assert_true(abs(pipeline.predict(X).item(21) - 43.0) < 1e-12)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
