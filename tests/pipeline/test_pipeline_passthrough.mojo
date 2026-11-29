"""Exercise identity steps with real dense estimators and typed pipeline access."""
from moxie.base import clone
from moxie.dummy import DummyRegressor
from moxie.pipeline import Passthrough, make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArray, Shape, zeros
from std.testing import assert_equal, assert_false, assert_raises, assert_true


def check[dtype: DType]() raises:
    comptime Identity = Passthrough[NDArray[dtype]]
    var X = zeros[dtype](Shape(2, 1))
    X.itemset(1, 2)
    var y = zeros[dtype](Shape(2))
    y.itemset(1, 8)

    var predictor = make_pipeline(Identity(), DummyRegressor[dtype]())
    assert_false(predictor.__sklearn_is_fitted__())
    _ = predictor.fit(X, y)
    var predictions = predictor.predict(X)
    assert_equal(predictor.named_steps().keys()[0], "passthrough")
    assert_equal(predictions.shape, Shape(2))
    with assert_raises(contains="AttributeError"):
        _ = predictor.n_features_in_()
    with assert_raises(contains="dummyregressor"):
        _ = predictor.get_feature_names_out()

    var prefix = make_pipeline(Identity(), StandardScaler[dtype]())
    var prefix_values = prefix.fit_transform(X)
    var prefix_names = prefix.get_feature_names_out()
    assert_equal(prefix_names[0], "x0")

    var tail = make_pipeline(StandardScaler[dtype](), Identity())
    assert_false(tail.__sklearn_is_fitted__())
    assert_false(tail.slice[]().__sklearn_is_fitted__())
    assert_true(tail.slice[-1]().__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = tail.transform(X)
    var tail_values = tail.fit_transform(X)
    assert_true(tail.__sklearn_is_fitted__())
    var explicit_names: List[String] = ["height"]
    var tail_names = tail.get_feature_names_out(explicit_names.copy())
    assert_equal(tail_names[0], "height")
    assert_equal(tail.n_features_in_(), 1)
    var original = tail.inverse_transform(tail_values)
    var fresh = clone(tail)
    assert_false(fresh.__sklearn_is_fitted__())
    var shifted = X.copy()
    shifted.itemset(0, 4)
    shifted.itemset(1, 6)
    _ = fresh.fit(shifted)
    var refit = fresh.transform(X)
    var from_original = tail.transform(X)
    assert_equal(from_original.item(0), tail_values.item(0))

    var identity = make_pipeline(Identity(), Identity())
    assert_true(identity.__sklearn_is_fitted__())
    var names = identity.named_steps().keys()
    assert_equal(names[0], "passthrough-1")
    assert_equal(names[1], "passthrough-2")
    assert_equal(identity.get_feature_names_out(explicit_names.copy())[0], "height")
    with assert_raises(contains="explicit input feature names"):
        _ = identity.get_feature_names_out()
    var input_copy = identity.transform(X)
    assert_equal(input_copy.shape, X.shape)
    assert_equal(input_copy.item(0), X.item(0))
    assert_equal(input_copy.item(1), X.item(1))
    input_copy.itemset(0, 99)
    assert_equal(X.item(0), 0)

    var nested = make_pipeline(Identity(), fresh^)
    _ = nested.fit(X)
    var nested_values = nested.transform(X)
    assert_equal(len(nested), 2)
    assert_equal(nested.get_feature_names_out()[0], "x0")

    var flat = make_pipeline(StandardScaler[dtype](), Identity(), Identity())
    assert_false(flat.flat_slice[]().__sklearn_is_fitted__())
    assert_false(flat.flat_slice[stop=-1]().__sklearn_is_fitted__())
    assert_true(flat.flat_slice[1]().__sklearn_is_fitted__())
    _ = flat.fit(X)
    assert_true(flat.flat_slice[]().__sklearn_is_fitted__())
    assert_true(flat.flat_slice[stop=-1]().__sklearn_is_fitted__())

    print(String(dtype), predictions.item(0), predictions.item(1),
          prefix_values.item(0), prefix_values.item(1),
          tail_values.item(0), tail_values.item(1),
          original.item(0), original.item(1), refit.item(0), refit.item(1),
          nested_values.item(0), nested_values.item(1),
          prefix_names[0], tail_names[0])


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
