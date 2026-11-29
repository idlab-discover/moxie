from std.math import inf, nan
from std.testing import TestSuite, assert_equal, assert_false, assert_raises, assert_true

from moxie._labels import StringTarget
from moxie.base import clone
from moxie.ensemble import GradientBoostingClassifier, GradientBoostingStage
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArray, Shape, Strides, full

comptime Values = NDArray[DType.float64]


def test_weighted_strided_binary_and_clone() raises:
    var X = Values(Shape(12, 2))
    var y = NDArray[DType.int64](Shape(12))
    var weights = full[DType.float64](Shape(12, 2), 0.0)
    for i in range(12):
        X.unsafe_set(i * 2 + 1, Float64(i))
        y.unsafe_set(i, Int64(-11 if i < 6 else 27))
        weights.unsafe_set(i * 2 + 1, Float64(1 + i % 3))
    var view = X.view_with_layout(Shape(12, 1), Strides(2, 1), 1)
    var weight = weights.view_with_layout(Shape(12), Strides(2), 1)
    var model = GradientBoostingClassifier[label_dtype=DType.int64](
        n_estimators=4, criterion="friedman_mse", random_state=4,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.predict_proba(view)
    with assert_raises(contains="NotFittedError"):
        _ = model.get_classes()
    _ = model.fit(view, y, sample_weight=weight)
    assert_equal(model.score(view, y, weight.copy()), 1.0)
    assert_equal(model.get_classes().unsafe_get(0), -11)
    assert_equal(model.get_classes().unsafe_get(1), 27)
    assert_equal(model.decision_function(view).ndim, 1)
    assert_equal(model.apply(view).shape[2], 1)
    assert_equal(len(model.staged_predict(view)), 4)
    assert_equal(len(model.staged_decision_function(view)), 4)
    assert_equal(len(model.staged_predict_proba(view)), 4)
    assert_equal(model.feature_importances_().unsafe_get(0), 1.0)
    assert_equal(model.fit_warnings[0].category, "FutureWarning")
    var trees = model.estimators_()
    trees[0][0].tree_.value.unsafe_set(1, 1000)
    assert_equal(model.score(view, y), 1.0)
    assert_false(clone(model).__sklearn_is_fitted__())
    var wrong_weight = full[DType.float64](Shape(2), 1.0)
    with assert_raises(contains="ValueError"):
        _ = model.fit(view, y, sample_weight=wrong_weight)
    assert_equal(model.score(view, y), 1.0)
    _ = model.set_params(n_estimators=2).fit(view, y)
    assert_equal(len(model), 2)


def test_string_multiclass_pipeline() raises:
    var X = Values(Shape(9, 1))
    for i in range(9):
        X.unsafe_set(i, Float64(i))
    var y = StringTarget(["z", "z", "z", "a", "a", "a", "b", "b", "b"])
    var model = GradientBoostingClassifier[string_labels=True](
        n_estimators=3, max_depth=2, random_state=0, warm_start=True,
    )
    var pipeline = make_pipeline(StandardScaler(), model.copy())
    _ = pipeline.fit(X, y)
    assert_equal(pipeline.score(X, y), 1.0)
    _ = model.fit(X, y)
    _ = model.set_params(n_estimators=4).fit(X, y)
    assert_equal(model.get_classes().get(0), "a")
    assert_equal(model.get_classes().get(2), "z")
    assert_equal(model.decision_function(X).shape[1], 3)
    assert_equal(model.apply(X).shape[2], 3)
    assert_equal(len(model.estimators_()[0]), 3)
    var changed = StringTarget(["w", "w", "w", "a", "a", "a", "b", "b", "b"])
    with assert_raises(contains="warm-start"):
        _ = model.fit(X, changed)


def test_invalid_inputs_and_column_target() raises:
    var X = full[DType.float32](Shape(6, 1), 1.0)
    var y = Values(Shape(6, 1))
    var weights = Values(Shape(6))
    for i in range(6):
        y.unsafe_set(i, Float64(i % 2))
        weights.unsafe_set(i, Float64(i % 2))
    var model = GradientBoostingClassifier[DType.float32](
        n_estimators=1, random_state=7,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.staged_predict(X)
    with assert_raises(contains="NotFittedError"):
        _ = model.staged_decision_function(X)
    _ = model.fit(X, y)
    assert_equal(model.fit_warnings[0].category, "DataConversionWarning")
    with assert_raises(contains="a minimum of 2 classes"):
        _ = model.fit(X, y, sample_weight=weights)
    var invalid = full[DType.float32](Shape(6, 1), nan[DType.float32]())
    with assert_raises(contains="finite features"):
        _ = model.fit(invalid, y)
    with assert_raises(contains="finite features"):
        _ = model.predict(invalid)
    with assert_raises(contains="ValueError"):
        _ = model.predict(full[DType.float32](Shape(6, 2), 1.0))
    with assert_raises(contains="ValueError"):
        _ = model.fit(X, full[DType.float64](Shape(6), inf[DType.float64]()))
    assert_equal(model.apply(invalid).unsafe_get(0), 0.0)
    assert_equal(model.predict(X).unsafe_get(0), 1.0)
    var params = model.get_params()
    params.loss = "exponential"
    _ = model.set_params(params)
    y.unsafe_set(0, 2.0)
    with assert_raises(contains="only supported for binary classification"):
        _ = model.fit(X, y)


def test_monitor_sees_completed_multiclass_stage() raises:
    var X = Values(Shape(12, 1))
    var y = Values(Shape(12))
    for i in range(12):
        X.unsafe_set(i, Float64(i))
        y.unsafe_set(i, Float64(i // 4))
    var model = GradientBoostingClassifier(n_estimators=6, random_state=7)
    var calls = 0

    def monitor(stage: GradientBoostingStage, raw: Values, in_bag: List[Bool]) raises {mut calls} -> Bool:
        assert_equal(stage.iteration, 0)
        assert_true(stage.train_score > 0.0)
        assert_false(Bool(stage.oob_score))
        assert_false(Bool(stage.oob_improvement))
        assert_equal(raw.ndim, 2)
        assert_equal(raw.shape[0], 12)
        assert_equal(raw.shape[1], 3)
        for selected in in_bag:
            assert_true(selected)
        calls += 1
        return True

    _ = model.fit(X, y, monitor=monitor)
    assert_equal(calls, 1)
    assert_equal(model.get_params().n_estimators, 6)
    assert_equal(len(model), 1)
    assert_equal(model.n_trees_per_iteration_, 3)
    assert_equal(len(model.staged_predict_proba(X)), 1)

    def fail(stage: GradientBoostingStage, raw: Values, in_bag: List[Bool]) raises -> Bool:
        raise Error("monitor failed")

    with assert_raises(contains="monitor failed"):
        _ = model.fit(X, y, monitor=fail)
    assert_equal(len(model), 1)
    _ = model.fit(X, y)
    assert_equal(len(model), 6)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
