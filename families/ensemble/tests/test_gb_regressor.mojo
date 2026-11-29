from std.testing import TestSuite, assert_equal, assert_false, assert_raises, assert_true

from moxie.base import clone
from moxie.ensemble import GradientBoostingRegressor, GradientBoostingStage
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArray, Shape, Strides, full

comptime Values = NDArray[DType.float64]


def test_unfitted_clone_and_repeat_fit() raises:
    var X = Values(Shape(8, 1))
    var y = Values(Shape(8))
    for i in range(8):
        X.unsafe_set(i, Float64(i))
        y.unsafe_set(i, Float64(i * i))
    var model = GradientBoostingRegressor(n_estimators=3, random_state=31)
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(X)
    with assert_raises(contains="NotFittedError"):
        _ = model.staged_predict(X)
    with assert_raises(contains="NotFittedError"):
        _ = model.apply(X)
    with assert_raises(contains="NotFittedError"):
        _ = model.estimators_()
    with assert_raises(contains="NotFittedError"):
        _ = model.init_()
    with assert_raises(contains="NotFittedError"):
        _ = model.get_feature_importances()

    _ = model.fit(X, y)
    assert_equal(len(model), 3)
    assert_equal(len(model.estimators_()), 3)
    assert_equal(model.apply(X).shape[0], 8)
    assert_equal(model.apply(X).shape[1], 3)
    assert_false(Bool(model.oob_score_))
    assert_equal(model.oob_scores_.size, 0)
    assert_equal(model.feature_importances_().unsafe_get(0), 1.0)
    var fitted_prediction = model.predict(X)
    var fitted_copy = model.copy()
    var cloned = clone(model)
    assert_equal(cloned.get_params().n_estimators, 3)
    assert_false(cloned.__sklearn_is_fitted__())
    var members = model.estimators_()
    members[0].tree_.value.unsafe_set(0, 300.0)
    for i in range(8):
        assert_equal(model.predict(X).unsafe_get(i), fitted_prediction.unsafe_get(i))

    var constant = full[DType.float64](Shape(8), 5.0)
    _ = model.set_params(n_estimators=1).fit(X, constant)
    assert_equal(len(model), 1)
    assert_equal(model.predict(X).unsafe_get(0), 5.0)
    assert_equal(fitted_copy.predict(X).unsafe_get(0), fitted_prediction.unsafe_get(0))


def test_invalid_input_preserves_fit_and_fit_warnings() raises:
    var X = full[DType.float64](Shape(6, 1), 1.0)
    var y = full[DType.float64](Shape(6), 3.0)
    var model = GradientBoostingRegressor(n_estimators=1, criterion="friedman_mse", random_state=7)
    _ = model.fit(X, y)
    assert_equal(len(model.fit_warnings), 1)
    assert_equal(model.fit_warnings[0].category, "FutureWarning")
    var wrong_weight = full[DType.float64](Shape(2), 1.0)
    var invalid = full[DType.float64](Shape(6, 1), Float64("nan"))
    var wrong_columns = full[DType.float64](Shape(6, 2), 1.0)
    var bad_target = full[DType.float64](Shape(6), Float64("inf"))
    with assert_raises(contains="ValueError"):
        _ = model.fit(X, y, sample_weight=wrong_weight)
    with assert_raises(contains="ValueError"):
        _ = model.fit(invalid, y)
    with assert_raises(contains="ValueError"):
        _ = model.fit(X, bad_target)
    with assert_raises(contains="ValueError"):
        _ = model.predict(invalid)
    with assert_raises(contains="ValueError"):
        _ = model.predict(wrong_columns)
    var params = model.get_params()
    params.warm_start = True
    params.n_estimators = 0
    _ = model.set_params(params)
    with assert_raises(contains="ValueError"):
        _ = model.fit(X, y)
    assert_equal(model.predict(X).unsafe_get(0), 3.0)
    assert_equal(model.apply(invalid).unsafe_get(0), 0.0)
    assert_equal(len(model.fit_warnings), 1)
    params.warm_start = False
    params.n_estimators = 1
    params.criterion = "deprecated"
    _ = model.set_params(params).fit(X, y)
    assert_equal(len(model.fit_warnings), 0)


def test_float32_strided_weighted_fit_and_warm_start() raises:
    var X = full[DType.float32](Shape(12, 2), 0.0)
    var y = full[DType.float64](Shape(12, 2), 0.0)
    var w = full[DType.float64](Shape(12, 2), 0.0)
    for i in range(12):
        X.unsafe_set(i * 2 + 1, Float32(11 - i))
        y.unsafe_set(i * 2 + 1, Float64((11 - i) * (11 - i)))
        w.unsafe_set(i * 2 + 1, Float64(i + 1))
    var features = X.view_with_layout(Shape(12, 1), Strides(-2, 1), 23)
    var targets = y.view_with_layout(Shape(12, 1), Strides(-2, 1), 23)
    var weights = w.view_with_layout(Shape(12), Strides(-2), 23)
    var warm = GradientBoostingRegressor[DType.float32](
        n_estimators=2, subsample=0.75, warm_start=True, random_state=8,
    )
    var single = GradientBoostingRegressor[DType.float32](
        n_estimators=5, subsample=0.75, random_state=8,
    )
    _ = warm.fit(features, targets, sample_weight=weights)
    _ = warm.set_params(n_estimators=5).fit(features, targets, sample_weight=weights)
    _ = single.fit(features, targets, sample_weight=weights)
    var expected = single.predict(features)
    var stages = warm.staged_predict(features)
    assert_equal(len(stages), 5)
    assert_equal(warm.oob_scores_.size, 5)
    assert_equal(warm.fit_warnings[0].category, "DataConversionWarning")
    for i in range(expected.size):
        assert_equal(stages[4].unsafe_get(i), expected.unsafe_get(i))
    with assert_raises(contains="warm start"):
        _ = warm.set_params(n_estimators=4).fit(features, targets, sample_weight=weights)
    assert_equal(len(warm), 5)


def test_float64_pipeline() raises:
    var X = Values(Shape(8, 1))
    var y = Values(Shape(8))
    for i in range(8):
        X.unsafe_set(i, Float64(i))
        y.unsafe_set(i, Float64(i))
    var scaler = StandardScaler()
    var direct = GradientBoostingRegressor(n_estimators=2, random_state=8)
    _ = scaler.fit(X)
    _ = direct.fit(scaler.transform(X), y)
    var pipeline = make_pipeline(StandardScaler(), GradientBoostingRegressor(n_estimators=2, random_state=8))
    _ = pipeline.fit(X, y)
    var expected = direct.predict(scaler.transform(X))
    var predicted = pipeline.predict(X)
    for i in range(expected.size):
        assert_equal(expected.unsafe_get(i), predicted.unsafe_get(i))
    assert_true(pipeline.score(X, y) > 0.0)


def test_monitor_stops_and_preserves_warm_fit_on_error() raises:
    var X = Values(Shape(12, 1))
    var y = Values(Shape(12))
    for i in range(12):
        X.unsafe_set(i, Float64(i))
        y.unsafe_set(i, Float64(i))
    var weights = full[DType.float64](Shape(12), 2.0)
    var model = GradientBoostingRegressor(
        n_estimators=6, warm_start=True, subsample=0.75, random_state=7,
    )
    var calls = 0

    def monitor(stage: GradientBoostingStage, raw: Values, in_bag: List[Bool]) raises {mut calls} -> Bool:
        assert_equal(stage.iteration, calls)
        assert_true(Bool(stage.oob_score))
        assert_true(Bool(stage.oob_improvement))
        assert_equal(raw.ndim, 1)
        assert_equal(raw.size, 12)
        assert_equal(len(in_bag), 12)
        calls += 1
        return calls == 2

    _ = model.fit(X, y, monitor=monitor, sample_weight=weights)
    assert_equal(calls, 2)
    assert_equal(model.get_params().n_estimators, 6)
    assert_equal(len(model), 2)
    assert_equal(model.oob_scores_.size, 2)
    var before = model.predict(X)

    def fail(stage: GradientBoostingStage, raw: Values, in_bag: List[Bool]) raises -> Bool:
        assert_equal(stage.iteration, 2)
        raise Error("monitor failed")

    with assert_raises(contains="monitor failed"):
        _ = model.fit(X, y, monitor=fail)
    assert_equal(len(model), 2)
    var after = model.predict(X)
    for i in range(before.size):
        assert_equal(before.unsafe_get(i), after.unsafe_get(i))
    _ = model.fit(X, y, sample_weight=weights)
    var direct = GradientBoostingRegressor(n_estimators=6, subsample=0.75, random_state=7)
    _ = direct.fit(X, y, sample_weight=weights)
    var expected = direct.predict(X)
    var continued = model.predict(X)
    for i in range(expected.size):
        assert_equal(expected.unsafe_get(i), continued.unsafe_get(i))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
