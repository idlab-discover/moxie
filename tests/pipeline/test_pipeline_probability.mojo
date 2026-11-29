"""Probability dispatch probes and real dense DummyClassifier integration."""
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import SupervisedEstimator, UnsupervisedEstimator, ProbabilityAvailability, ProbabilityPredictor, LogProbabilityPredictor, TransformerMixin, FitTransformer, ClassifierMixin, clone
from moxie.pipeline import Passthrough, Pipeline, UnsupervisedPipeline
from moxie.dummy import DummyClassifier, Label
from numojo import NDArray, Shape, zeros
from test_sequential import Shift, Recorder, Fused, Unsupervised


struct ProbabilityProbe[logs: Bool = True, available: Bool = True](
    SupervisedEstimator, UnsupervisedEstimator, ProbabilityAvailability,
    LogProbabilityPredictor where logs,
):
    comptime Input = Int
    comptime Target = Int
    comptime Prediction = Int
    comptime Probabilities = Int
    comptime Params = Int
    var child: Recorder
    def __init__(out self):
        self.child = Recorder()
    def get_params(self, deep: Bool = True) raises -> Int:
        return 0
    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Int,
    ) raises -> ref[self] Self:
        return self
    def __sklearn_clone__(self) raises -> Self:
        return Self()
    def __sklearn_is_fitted__(self) -> Bool:
        return self.child.fitted
    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Int,
        ref[y_origin] y: Int,
    ) raises -> ref[self] Self:
        _ = self.child.fit(X, y)
        return self
    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Int,
        y: Optional[Int] = None,
    ) raises -> ref[self] Self:
        _ = self.child.fit(X, y.or_else(0))
        return self
    def predict(self, X: Int) raises -> Int:
        raise Error("probability methods must not call predict")
    def has_predict_proba(self) raises -> Bool:
        return Self.available
    def predict_proba(self, X: Int) raises -> Int:
        if not self.has_predict_proba():
            raise Error("AttributeError: predict_proba is disabled")
        if X < 0:
            raise Error("ValueError: probability probe input")
        return 100 * X + self.child.seen
    def predict_log_proba(self, X: Int) raises -> Int where Self.logs:
        if X < 0:
            raise Error("ValueError: log probability probe input")
        # Deliberately distinct token: proves direct dispatch, not log(proba).
        return -10 * X - self.child.seen


struct LabelCopy[dtype: DType](TransformerMixin, FitTransformer):
    comptime Input = NDArray[Self.dtype]
    comptime Target = List[Label]
    comptime Transformed = Self.Input
    comptime Params = Int
    var fitted: Bool
    def __init__(out self):
        self.fitted = False
    def get_params(self, deep: Bool = True) raises -> Int:
        return 0
    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Int,
    ) raises -> ref[self] Self:
        return self
    def __sklearn_clone__(self) raises -> Self:
        return Self()
    def __sklearn_is_fitted__(self) -> Bool:
        return self.fitted
    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        self.fitted = True
        return X.copy()
    def transform(self, X: Self.Input) raises -> Self.Transformed:
        if not self.fitted:
            raise Error("NotFittedError: label copy fixture")
        return X.copy()


def through_trait[P: ProbabilityPredictor](pipe: P, X: P.Input) raises -> P.Probabilities:
    return pipe.predict_proba(X)


def through_log_trait[P: LogProbabilityPredictor](pipe: P, X: P.Input) raises -> P.Probabilities:
    return pipe.predict_log_proba(X)


def dense[dtype: DType]() raises:
    var X = zeros[dtype](Shape(4, 2))
    var y: List[Label] = [Label(9), Label(2), Label(9), Label(9)]
    var pipe = Pipeline(LabelCopy[dtype](), DummyClassifier[False, dtype]())
    with assert_raises():
        _ = pipe.predict_proba(X)
    with assert_raises():
        _ = pipe.predict_log_proba(X)
    _ = pipe.fit(X, y)
    var probs = through_trait(pipe, X)
    var logs = through_log_trait(pipe, X)
    comptime assert type_of(probs) == NDArray[DType.float64]
    assert_equal(probs.shape[0], 4)
    assert_equal(probs.shape[1], 2)
    assert_equal(logs.shape[0], 4)
    assert_equal(logs.shape[1], 2)
    assert_equal(pipe.estimator.classes_[0].integer, 2)
    assert_equal(pipe.estimator.classes_[1].integer, 9)
    for i in range(4):
        assert_equal(Float64(probs.item(i, 0)), 0.25)
        assert_equal(Float64(probs.item(i, 1)), 0.75)
    print("prob_dense", Int(dtype == DType.float64), probs.item(0, 0), probs.item(0, 1), logs.item(0, 0), logs.item(0, 1))
    probs.itemset(0, 0)
    assert_equal(Float64(pipe.predict_proba(X).item(0, 0)), 0.25)
    var fresh = clone(pipe)
    with assert_raises():
        _ = fresh.predict_proba(X)
    with assert_raises():
        _ = fresh.predict_log_proba(X)
    var params = fresh.get_params()
    params.estimator.strategy = "most_frequent"
    _ = fresh.set_params(params)
    _ = fresh.fit(X, y)
    var hard = fresh.predict_proba(X)
    var hard_logs = fresh.predict_log_proba(X)
    assert_equal(Float64(hard.item(0, 0)), 0.0)
    assert_equal(Float64(hard.item(0, 1)), 1.0)
    print("prob_hard", Int(dtype == DType.float64), hard.item(0, 0), hard.item(0, 1), hard_logs.item(0, 0), hard_logs.item(0, 1))
    var one: List[Label] = [Label(7), Label(7), Label(7), Label(7)]
    _ = pipe.fit(X, one)
    assert_equal(pipe.predict_proba(X).shape[1], 1)
    assert_equal(Float64(pipe.predict_proba(X).item(0)), 1.0)
    assert_equal(Float64(pipe.predict_log_proba(X).item(0)), 0.0)
    assert_equal(Float64(fresh.predict_proba(X).item(0, 1)), 1.0)


def check_optional_log_probability_metadata() raises:
    var direct = UnsupervisedPipeline(Unsupervised(), ProbabilityProbe())
    direct.transformer.copy_request.set("first_copy")
    var flags = {"first_copy": False}
    with assert_raises(contains="NotFittedError"):
        _ = direct.predict_log_proba(1, metadata=flags)
    _ = direct.fit(5)
    assert_equal(direct.predict_log_proba(1, metadata={}), through_log_trait(direct, 1))

    # The outer passthrough has no copy request of its own. Both flags must
    # reach the nested final pipeline, including its mutable intermediate.
    var inner = UnsupervisedPipeline(Unsupervised[True](), ProbabilityProbe())
    inner.transformer.copy_request.set("second_copy")
    var middle = UnsupervisedPipeline(Unsupervised(), inner^)
    middle.transformer.copy_request.set("first_copy")
    var nested = UnsupervisedPipeline(Passthrough[Int](), middle^)
    _ = nested.fit(5)
    var query = 1
    var plain = direct.predict_log_proba(query, metadata={})
    var direct_false = direct.predict_log_proba(query, metadata=flags)
    var direct_true = direct.predict_log_proba(query, metadata={"first_copy": True})
    var nested_both = nested.predict_log_proba(
        query, metadata={"first_copy": True, "second_copy": False},
    )
    var nested_inner_only = nested.predict_log_proba(
        query, metadata={"second_copy": True},
    )
    assert_equal(query, 1)

    with assert_raises(contains="unexpected metadata keys"):
        _ = nested.predict_log_proba(-1, metadata={"unknown": False})
    with assert_raises(contains="negative transform input"):
        _ = nested.predict_log_proba(-1, metadata={"second_copy": False})
    nested.estimator.transformer.copy_request.set(False)
    with assert_raises(contains="unexpected metadata keys"):
        _ = nested.predict_log_proba(-1, metadata={"copy": False})
    nested.estimator.transformer.copy_request.set(None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = nested.predict_log_proba(-1, metadata={"copy": False})
    print(String(
        "result|optional_log_probability|plain=", plain, "|direct_false=", direct_false,
        "|direct_true=", direct_true, "|nested=", nested_both,
        "|nested_inner_only=", nested_inner_only,
    ))


def main() raises:
    comptime assert not conforms_to(Pipeline[Shift, Recorder], ProbabilityPredictor)
    comptime assert conforms_to(Pipeline[Shift, ProbabilityProbe[False]], ProbabilityPredictor)
    comptime assert not conforms_to(Pipeline[Shift, ProbabilityProbe[False]], LogProbabilityPredictor)
    comptime assert not conforms_to(Pipeline[Shift, ProbabilityProbe[True]], ClassifierMixin)
    var pipe = Pipeline(Shift(), ProbabilityProbe())
    with assert_raises():
        _ = pipe.predict_proba(1)
    with assert_raises():
        _ = pipe.predict_log_proba(1)
    _ = pipe.fit(5, 7)
    assert_equal(through_trait(pipe, 1), 307)
    assert_equal(through_log_trait(pipe, 1), -37)
    print("prob_scalar", pipe.predict_proba(1), pipe.predict_log_proba(1))
    with assert_raises():
        _ = pipe.predict_proba(-10)
    with assert_raises():
        _ = pipe.predict_log_proba(-10)
    var fresh = clone(pipe)
    with assert_raises():
        _ = fresh.predict_log_proba(1)
    var params = fresh.get_params()
    params.transformer = 4
    _ = fresh.set_params(params)
    _ = fresh.fit(5, 7)
    _ = pipe.fit(8, 7)
    print("prob_refit", fresh.predict_proba(1), fresh.predict_log_proba(1), pipe.predict_proba(1), pipe.predict_log_proba(1))
    with assert_raises():
        _ = pipe.fit(-1, 7)
    assert_true(pipe.__sklearn_is_fitted__())
    with assert_raises():
        _ = pipe.predict_proba(1)
    with assert_raises():
        _ = pipe.predict_log_proba(1)
    with assert_raises():
        _ = pipe.fit(5, -1)
    assert_false(pipe.__sklearn_is_fitted__())
    with assert_raises():
        _ = pipe.predict_proba(1)
    with assert_raises():
        _ = pipe.predict_log_proba(1)
    var fused = Pipeline(Fused(), ProbabilityProbe())
    _ = fused.fit(5, 7)
    print("prob_fused", fused.predict_proba(1), fused.predict_log_proba(1))
    assert_equal(fused.transformer.calls, 1)
    var nested = Pipeline(Shift(2), Pipeline(Shift(4), ProbabilityProbe()))
    _ = nested.fit(5, 7)
    print("prob_nested", nested.predict_proba(1), nested.predict_log_proba(1))
    assert_equal(nested.flat_slice[]().predict_proba(1), nested.predict_proba(1))
    assert_equal(nested.flat_slice[stop=-1]().predict_proba(1), 1007)
    assert_equal(nested.flat_slice[1]().predict_proba(3), nested.predict_proba(1))
    assert_equal(nested.flat_slice[-1]().predict_proba(7), nested.predict_proba(1))
    var only = Pipeline(Shift(), ProbabilityProbe[False]())
    _ = only.fit(5, 7)
    assert_equal(only.predict_proba(1), 307)
    comptime assert not conforms_to(UnsupervisedPipeline[Unsupervised[], Unsupervised[]], ProbabilityPredictor)
    comptime assert not conforms_to(UnsupervisedPipeline[Unsupervised[], ProbabilityProbe[False]], LogProbabilityPredictor)
    comptime assert not conforms_to(UnsupervisedPipeline[Unsupervised[], ProbabilityProbe[True]], ClassifierMixin)
    var disabled = UnsupervisedPipeline(Unsupervised(), ProbabilityProbe[False, False]())
    assert_false(disabled.has_predict_proba())
    _ = disabled.fit(5, 7)
    assert_false(disabled.has_predict_proba())
    with assert_raises(contains="predict_proba is disabled"):
        _ = disabled.predict_proba(1)
    var optional_target = UnsupervisedPipeline(Unsupervised(), ProbabilityProbe())
    assert_true(optional_target.has_predict_proba())
    with assert_raises(contains="NotFittedError"):
        _ = optional_target.predict_log_proba(1)
    _ = optional_target.fit(5, 7)
    assert_equal(through_trait(optional_target, 1), 210)
    assert_equal(through_log_trait(optional_target, 1), -30)
    with assert_raises(contains="negative transform input"):
        _ = optional_target.predict_log_proba(-1)
    check_optional_log_probability_metadata()
    dense[DType.float32]()
    dense[DType.float64]()
