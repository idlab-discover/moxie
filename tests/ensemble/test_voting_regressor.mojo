from std.memory import bitcast
from std.sys import argv
from std.testing import TestSuite, assert_almost_equal, assert_equal, assert_false, assert_raises, assert_true

from moxie.base import clone
from moxie.ensemble import VotingRegressor
from moxie.linear_model import LinearRegression
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.tree import DecisionTreeRegressor
from numojo import NDArray, Shape, Strides, full

comptime Values = NDArray[DType.float64]
comptime Linear = LinearRegression[DType.float64]
comptime Tree = DecisionTreeRegressor[feature_dtype=DType.float64]
comptime Voting = VotingRegressor[DType.float64, Linear, Tree]


def _voting() raises -> Voting:
    return Voting(["linear", "tree"], (Linear(), Tree(max_depth=2, random_state=17)))


def test_lifecycle_configuration_and_inspection() raises:
    var X = Values(Shape(6, 1))
    var y = Values(Shape(6))
    for row in range(6):
        X.unsafe_set(row, Float64(row))
        y.unsafe_set(row, Float64(row * row))
    var model = _voting()
    with assert_raises(contains="NotFittedError: This VotingRegressor instance is not fitted yet."):
        _ = model.predict(X)
    with assert_raises(contains="NotFittedError: This VotingRegressor instance is not fitted yet."):
        _ = model.estimators_[0]()
    with assert_raises(contains="AttributeError: VotingRegressor object has no n_features_in_ attribute."):
        _ = model.n_features_in_()
    with assert_raises(contains="requires a target"):
        _ = model.fit_transform(X)

    var columns = model.fit_transform(X, y.copy())
    var prediction = model.predict(X)
    assert_equal(model.n_features_in_(), 1)
    assert_equal(columns.shape[1], 2)
    for row in range(6):
        assert_almost_equal(prediction.item(row), (columns.item(row, 0) + columns.item(row, 1)) / 2)
    assert_equal(model.get_feature_names_out(), ["votingregressor_linear", "votingregressor_tree"])
    with assert_raises(contains="ValueError: input_features should have length equal to number of features (1), got 2"):
        _ = model.get_feature_names_out(Optional[List[String]](["x", "extra"]))

    var fitted = model.named_estimators_[1]("tree")
    assert_true(Bool(fitted))
    with assert_raises(contains="name does not match"):
        _ = model.named_estimators_[1]("linear")
    var params = model.get_params()
    assert_false(params.estimators[0].__sklearn_is_fitted__())
    assert_false(params.estimators[1].__sklearn_is_fitted__())
    assert_false(clone(model).__sklearn_is_fitted__())

    var fitted_copy = model.copy()
    params.dropped = ["linear"]
    params.estimators[1] = Tree(max_depth=1, random_state=17)
    _ = model.set_params(params).fit(X, y.reshape(Shape(6, 1)))
    assert_false(Bool(model.named_estimators_[0]("linear")))
    assert_equal(model.get_feature_names_out(), ["votingregressor_tree"])
    assert_equal(model.transform(X).shape[1], 1)
    assert_equal(model.estimators_[1]().value().get_depth(), 1)
    assert_equal(fitted_copy.transform(X).shape[1], 2)
    assert_equal(fitted_copy.predict(X).item(5), prediction.item(5))
    var constant = full[DType.float64](Shape(6), 7.0)
    _ = model.fit(X, constant)
    assert_equal(model.predict(X).item(0), 7.0)


def test_invalid_config_and_failed_fit() raises:
    var X = full[DType.float64](Shape(6, 1), 2.0)
    var y = full[DType.float64](Shape(6), 3.0)
    var model = _voting()
    _ = model.fit(X, y)
    var params = model.get_params(deep=False)
    params.names = ["linear", "linear"]
    with assert_raises(contains="duplicate estimator name"):
        _ = model.set_params(params).fit(X, y)
    params.names = ["linear", "tree"]
    params.dropped = params.names.copy()
    with assert_raises(contains="all estimators are dropped"):
        _ = model.set_params(params).fit(X, y)
    params.dropped = []
    params.weights = Optional[List[Float64]]([Float64(1)])
    with assert_raises(contains="one weight"):
        _ = model.set_params(params).fit(X, y)
    params.weights = None
    params.n_jobs = 0
    with assert_raises(contains="n_jobs cannot be zero"):
        _ = model.set_params(params).fit(X, y)
    params.n_jobs = -1
    _ = model.set_params(params)
    with assert_raises(contains="one sample weight"):
        _ = model.fit(X, y, sample_weight=X)
    with assert_raises(contains="ValueError: X has 2 features, but VotingRegressor is expecting 1 features as input."):
        _ = model.predict(full[DType.float64](Shape(6, 2), 2.0))
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: [6, 2]"):
        _ = model.fit(X, full[DType.float64](Shape(2), 2.0))
    assert_equal(model.predict(X).item(0), 3.0)
    params.weights = Optional[List[Float64]]([Float64(1), Float64(-1)])
    _ = model.set_params(params).fit(X, y)
    with assert_raises(contains="weights sum to zero"):
        _ = model.predict(X)
    assert_equal(model.transform(X).shape[1], 2)


def test_scaled_pipeline() raises:
    var X = Values(Shape(8, 2))
    var y = Values(Shape(8))
    for row in range(8):
        X.unsafe_set(row * 2, Float64(row))
        X.unsafe_set(row * 2 + 1, Float64(row % 3))
        y.unsafe_set(row, Float64(row * row))
    var scaler = StandardScaler[DType.float64]()
    var scaled = scaler.fit_transform(X)
    var manual = _voting()
    _ = manual.fit(scaled, y)
    var pipeline = make_pipeline(StandardScaler[DType.float64](), _voting())
    _ = pipeline.fit(X, y)
    var prediction = pipeline.predict(X)
    var expected = manual.predict(scaled)
    for row in range(8):
        assert_almost_equal(prediction.item(row), expected.item(row))


def test_float32_strided_fit_and_transform() raises:
    comptime Tree32 = DecisionTreeRegressor[feature_dtype=DType.float32]
    var backing = NDArray[DType.float32](Shape(8, 2))
    var target = Values(Shape(8))
    var weight = Values(Shape(8))
    for row in range(8):
        backing.unsafe_set(row * 2, Float32(row))
        target.unsafe_set(row, Float64(row * row))
        weight.unsafe_set(row, Float64(row + 1))
    var X = backing.view_with_layout(Shape(4, 1), Strides(-4, 1), 14)
    var y = target.view_with_layout(Shape(4), Strides(-2), 7)
    var w = weight.view_with_layout(Shape(4), Strides(-2), 7)
    var model = VotingRegressor[DType.float32, Tree32](
        ["tree"], Tuple[Tree32](Tree32(max_depth=1, random_state=17)),
    )
    var columns = model.fit_transform(X, y, sample_weight=w)
    var tree = Tree32(max_depth=1, random_state=17)
    _ = tree.fit(X, y, sample_weight=w)
    var expected = tree.predict(X)
    for row in range(4):
        assert_equal(columns.item(row, 0), expected.item(row))


def _emit(values: Values):
    for i in range(values.size):
        print(bitcast[DType.int64](values.unsafe_get(i)))


def _parity(path: String) raises:
    var source = open(path, "r").read()
    var fields = source.split()
    var n = atol(String(fields[0]))
    var p = atol(String(fields[1]))
    var offset = 2
    var X = Values(Shape(n, p))
    var y = Values(Shape(n))
    var W = Values(Shape(n))
    for array in range(3):
        var size = X.size if array == 0 else n
        for i in range(size):
            var value = bitcast[DType.float64](Int64(atol(String(fields[offset]))))
            offset += 1
            if array == 0:
                X.unsafe_set(i, value)
            elif array == 1:
                y.unsafe_set(i, value)
            else:
                W.unsafe_set(i, value)

    var model = _voting()
    var params = model.get_params()
    for mode in range(4):
        params.weights = None
        params.dropped = []
        if mode == 1:
            params.weights = Optional[List[Float64]]([Float64(2), Float64(5)])
        elif mode == 2:
            params.weights = Optional[List[Float64]]([Float64(-2), Float64(5)])
        elif mode == 3:
            params.weights = Optional[List[Float64]]([Float64(91), Float64(2)])
            params.dropped = ["linear"]
        _ = model.set_params(params)
        if mode == 0:
            _ = model.fit(X, y)
        else:
            _ = model.fit(X, y, sample_weight=W)
        _emit(model.transform(X))
        _emit(model.predict(X))
        print(bitcast[DType.int64](model.score(X, y, W.copy())))
        for name in model.get_feature_names_out():
            print(name)


def main() raises:
    if len(argv()) == 2:
        _parity(String(argv()[1]))
    else:
        TestSuite.discover_tests[__functions_in_module()]().run()
