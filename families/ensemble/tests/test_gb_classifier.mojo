from std.math import inf, nan
from std.testing import TestSuite, assert_equal, assert_false, assert_raises, assert_true

from moxie.utils.multiclass import StringTarget
from moxie.utils._random import check_random_state
from moxie.base import ProbabilityPredictor, SupervisedEstimator, clone
from moxie.ensemble import GradientBoostingClassifier, GradientBoostingStage
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.tree import DecisionTreeClassifier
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
    with assert_raises(contains="NotFittedError: This GradientBoostingClassifier instance is not fitted yet."):
        _ = model.predict_proba(view)
    with assert_raises(contains="NotFittedError: This GradientBoostingClassifier instance is not fitted yet."):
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
        init=DecisionTreeClassifier(max_depth=1, random_state=0),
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
    with assert_raises(contains="NotFittedError: This GradientBoostingClassifier instance is not fitted yet."):
        _ = model.staged_predict(X)
    with assert_raises(contains="NotFittedError: This GradientBoostingClassifier instance is not fitted yet."):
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


struct _StridedInitializer(SupervisedEstimator, ProbabilityPredictor, Copyable):
    comptime Input = Values
    comptime Target = Values
    comptime Prediction = Values
    comptime Probabilities = Values
    comptime Params = String

    var output_mode: String
    var fitted_rows: Int

    def __init__(out self, var output_mode: String, fitted_rows: Int = 0):
        self.output_mode = output_mode^
        self.fitted_rows = fitted_rows

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.output_mode.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.output_mode = params.copy()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self.output_mode.copy(), 0)

    def __sklearn_is_fitted__(self) -> Bool:
        return self.fitted_rows > 0

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        for row in range(y.size):
            assert_equal(y.unsafe_get(row), Float64(row % 2))
        # An initializer may borrow the default stream even when the booster
        # uses that stream for its own split and stages.
        with check_random_state() as rng:
            _ = rng[].random_sample()
        self.fitted_rows = X.shape[0]
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        raise Error("initializer must be called through predict_proba")

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        var rows = X.shape[0]
        var storage = full[DType.float64](Shape(rows, 5), nan[DType.float64]())
        for row in range(rows):
            storage.unsafe_set(row * 5 + 1, 0.75)
            storage.unsafe_set(row * 5 + 3, 0.25)
        var columns = 2 if self.output_mode == "valid" else 1
        return storage.view_with_layout(Shape(rows, columns), Strides(5, 2), 1)


def test_custom_initializer_lifecycle_and_validation() raises:
    var X = Values(Shape(12, 1))
    var y = NDArray[DType.int64](Shape(12))
    for row in range(12):
        X.unsafe_set(row, Float64(row))
        y.unsafe_set(row, Int64(7 if row % 2 else -3))
    var supplied = _StridedInitializer("valid", 99)
    var model = GradientBoostingClassifier[label_dtype=DType.int64, Initializer=_StridedInitializer](
        init=supplied.copy(), n_estimators=1, warm_start=True,
    )
    assert_equal(model.get_params().init[_StridedInitializer].fitted_rows, 0)
    with assert_raises(contains="NotFittedError: This GradientBoostingClassifier instance is not fitted yet."):
        _ = model.initial_estimator_()
    _ = model.fit(X, y)
    assert_equal(supplied.fitted_rows, 99)
    assert_false(clone(model).__sklearn_is_fitted__())
    var fitted = model.initial_estimator_()
    assert_equal(fitted.fitted_rows, 12)
    fitted.fitted_rows = 1
    assert_equal(model.initial_estimator_().fitted_rows, 12)
    with assert_raises(contains="use initial_estimator_()"):
        _ = model.init_()
    var params = model.get_params()
    params.init = _StridedInitializer("short", 99)
    params.n_estimators = 2
    _ = model.set_params(params).fit(X, y)
    assert_equal(model.initial_estimator_().output_mode, "valid")
    assert_equal(len(model.staged_predict_proba(X)), 2)
    params.warm_start = False
    _ = model.set_params(params)
    with assert_raises(contains="initial estimator does not support sample weights"):
        _ = model.fit(X, y, sample_weight=full[DType.float64](Shape(12), 1.0))
    with assert_raises(contains="one probability per sample and class"):
        _ = model.fit(X, y)
    assert_equal(model.initial_estimator_().output_mode, "valid")
    assert_equal(len(model.staged_predict_proba(X)), 2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
