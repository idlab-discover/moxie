from std.memory import bitcast
from std.sys import argv
from std.testing import TestSuite, assert_almost_equal, assert_equal, assert_false, assert_raises, assert_true

from moxie.base import clone
from moxie.ensemble import StackingCV, StackingRegressor
from moxie.linear_model import LinearRegression
from moxie.model_selection import IndexSplit, KFold
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.tree import DecisionTreeRegressor
from numojo import NDArray, Shape, Strides, full

comptime Values = NDArray[DType.float64]
comptime Linear = LinearRegression[DType.float64]
comptime Tree = DecisionTreeRegressor[feature_dtype=DType.float64]
comptime Stacking = StackingRegressor[DType.float64, Linear, Tree]


def _tree() raises -> Tree:
    return Tree(max_depth=2, random_state=17)


def _stacking() raises -> Stacking:
    return Stacking(["linear", "tree"], (Linear(), _tree()))


def _training_data() raises -> Tuple[Values, Values]:
    var X = Values(Shape(10, 1))
    var y = Values(Shape(10))
    for row in range(10):
        X.unsafe_set(row, Float64(row))
        y.unsafe_set(row, Float64(row * row))
    return (X^, y^)


def test_lifecycle_and_fitted_snapshots() raises:
    var data = _training_data()
    ref X = data[0]
    ref y = data[1]
    var model = _stacking()
    with assert_raises(contains="NotFittedError: This StackingRegressor instance is not fitted yet."):
        _ = model.predict(X)
    with assert_raises(contains="NotFittedError: This StackingRegressor instance is not fitted yet."):
        _ = model.final_estimator_()
    with assert_raises(contains="NotFittedError: This StackingRegressor instance is not fitted yet."):
        _ = model.estimators_[0]()
    with assert_raises(contains="requires a target"):
        _ = model.fit_transform(X)
    var columns = model.fit_transform(X, y.copy())
    var fitted = model.named_estimators_[1]("tree")
    assert_true(Bool(fitted))
    assert_equal(fitted.value().predict(X).item(9), columns.item(9, 1))
    assert_equal(model.n_features_in_(), 1)
    assert_equal(model.stack_method_(), ["predict", "predict"])
    assert_equal(model.get_feature_names_out(), ["stackingregressor_linear", "stackingregressor_tree"])
    with assert_raises(contains="name does not match"):
        _ = model.named_estimators_[1]("linear")
    with assert_raises(contains="ValueError: input_features should have length equal to number of features (1), got 2"):
        _ = model.get_feature_names_out(Optional[List[String]](["a", "b"]))
    with assert_raises(contains="ValueError: X has 2 features, but StackingRegressor is expecting 1 features as input."):
        _ = model.transform(full[DType.float64](Shape(10, 2), 0.0))

    var frozen = model.copy()
    var params = model.get_params()
    assert_false(params.estimators[0].__sklearn_is_fitted__())
    assert_false(clone(model).__sklearn_is_fitted__())
    params.dropped = ["linear"]
    params.passthrough = True
    _ = model.set_params(params).fit(X, y.reshape(Shape(10, 1)))
    assert_false(Bool(model.estimators_[0]()))
    assert_equal(model.stack_method_(), ["predict"])
    assert_equal(model.transform(X).item(9, 1), X.item(9, 0))
    assert_equal(
        model.get_feature_names_out(Optional[List[String]](["raw"])),
        ["stackingregressor_tree", "raw"],
    )
    assert_equal(frozen.transform(X).item(9, 1), columns.item(9, 1))
    _ = model.fit(X, full[DType.float64](Shape(10), 4.0))
    assert_almost_equal(model.predict(X).item(9), 4.0)


def test_rejections_preserve_last_successful_fit() raises:
    var data = _training_data()
    ref X = data[0]
    ref y = data[1]
    var model = _stacking()
    _ = model.fit(X, y)
    var expected = model.predict(X).item(0)
    var params = model.get_params()
    params.names = ["linear", "linear"]
    with assert_raises(contains="duplicate estimator name"):
        _ = model.set_params(params).fit(X, y)
    params.names = ["linear", "tree"]
    params.dropped = ["linear", "tree"]
    with assert_raises(contains="all estimators are dropped"):
        _ = model.set_params(params).fit(X, y)
    params.dropped = []
    params.n_jobs = 0
    with assert_raises(contains="n_jobs cannot be zero"):
        _ = model.set_params(params).fit(X, y)
    params.n_jobs = -1
    params.cv = StackingCV(11)
    with assert_raises(contains="n_splits"):
        _ = model.set_params(params).fit(X, y)
    var indices = full[DType.int64](Shape(1), 0)
    var splits = List[IndexSplit]()
    splits.append(IndexSplit(indices.copy(), indices^))
    params.cv = StackingCV(splits)
    with assert_raises(contains="partition"):
        _ = model.set_params(params).fit(X, y)
    with assert_raises(contains="one sample weight"):
        _ = model.fit(X, y, sample_weight=X)
    assert_equal(model.predict(X).item(0), expected)


def test_prefit_custom_final_and_clone() raises:
    var data = _training_data()
    ref X = data[0]
    ref y = data[1]
    var tree = _tree()
    _ = tree.fit(X, y)
    comptime Prefit = StackingRegressor[DType.float64, Tree, Final=Linear]
    var model = Prefit(
        ["tree"], (tree.copy(),), Linear(fit_intercept=False), cv=StackingCV("prefit"),
    )
    var params = model.get_params()
    assert_true(params.estimators[0].__sklearn_is_fitted__())
    var expected = tree.predict(X)
    _ = model.fit(X, full[DType.float64](Shape(10), 3.0))
    assert_equal(model.transform(X).item(9, 0), expected.item(9))
    assert_false(model.final_estimator_().fit_intercept)
    var unfitted = clone(model)
    assert_false(unfitted.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError: This DecisionTreeRegressor instance is not fitted yet."):
        _ = unfitted.fit(X, y)


def test_pipeline_and_float32_strided_passthrough() raises:
    var data = _training_data()
    ref X = data[0]
    ref y = data[1]
    var scaler = StandardScaler[DType.float64]()
    var scaled = scaler.fit_transform(X)
    var manual = _stacking()
    _ = manual.fit(scaled, y)
    var pipeline = make_pipeline(StandardScaler[DType.float64](), _stacking())
    _ = pipeline.fit(X, y)
    assert_almost_equal(pipeline.predict(X).item(8), manual.predict(scaled).item(8))

    comptime Tree32 = DecisionTreeRegressor[feature_dtype=DType.float32]
    var backing = NDArray[DType.float32](Shape(10, 2))
    for row in range(10):
        backing.unsafe_set(row * 2, Float32(row))
    var reversed = backing.view_with_layout(Shape(10, 1), Strides(-2, 1), 18)
    var model = StackingRegressor[DType.float32, Tree32](
        ["tree"], (Tree32(max_depth=2, random_state=17),),
        cv=StackingCV.from_cursor(KFold(3).split(10)), passthrough=True,
    )
    var features = model.fit_transform(reversed, y.copy())
    for row in range(10):
        assert_equal(features.item(row, 1), Float64(9 - row))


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
    var weights = Values(Shape(n))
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
                weights.unsafe_set(i, value)

    for mode in range(4):
        var model = _stacking()
        var params = model.get_params()
        if mode == 1:
            params.cv = StackingCV(KFold(4, shuffle=True, random_state=17))
            params.passthrough = True
        elif mode == 2:
            params.cv = StackingCV(3)
            params.dropped = ["linear"]
        elif mode == 3:
            params.cv = StackingCV("prefit")
            _ = params.estimators[0].fit(X, y, sample_weight=weights)
            _ = params.estimators[1].fit(X, y, sample_weight=weights)
        _ = model.set_params(params)
        var transformed: Values
        if mode == 1:
            transformed = model.fit_transform(X, y, sample_weight=weights)
        else:
            transformed = model.fit_transform(X, y.copy())
        _emit(transformed)
        _emit(model.predict(X))
        _emit(model.final_estimator_().coef_)
        print(bitcast[DType.int64](model.score(X, y, weights.copy())))
        for name in model.get_feature_names_out():
            print(name)
        for method in model.stack_method_():
            print(method)


def main() raises:
    if len(argv()) == 2:
        _parity(String(argv()[1]))
    else:
        TestSuite.discover_tests[__functions_in_module()]().run()
