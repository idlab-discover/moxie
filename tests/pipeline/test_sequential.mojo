from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import (
    ConfigurableTransformOutput, DecisionFunction, FitTransformer, LabeledTransformer, LogProbabilityPredictor,
    Predictor, SupervisedEstimator, SupervisedScorer, TransformerMixin,
    UnsupervisedEstimator, clone,
)
from moxie.frozen import FrozenEstimator
from moxie.pipeline import Pipeline, PredictivePipeline, TransformerPipeline, TransformingPipeline, make_pipeline
from moxie.metadata_routing import (
    MetadataRequest, MutableTransformCopyRequestProvider, TransformCopyRequestProvider,
)


struct Shift(
    SupervisedEstimator, Predictor, TransformerMixin, LabeledTransformer, ConfigurableTransformOutput,
    SupervisedScorer, LogProbabilityPredictor, DecisionFunction, Copyable,
):
    comptime Input = Int
    comptime Target = Int
    comptime Transformed = Int
    comptime LabeledOutput = Int
    comptime TransformOutput = Int
    comptime Probabilities = Int
    comptime Decision = Int
    comptime Prediction = Int
    comptime SampleWeight = Int
    comptime Params = Int
    var offset: Int
    var fitted: Bool
    var seen: Int
    var seen_y: Int

    def __init__(out self, offset: Int = 2):
        self.offset = offset
        self.fitted = False
        self.seen = 0
        self.seen_y = 0

    def get_params(self, deep: Bool = True) raises -> Int:
        return self.offset

    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Int,
    ) raises -> ref[self] Self:
        self.offset = params
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self.offset)

    def __sklearn_is_fitted__(self) -> Bool:
        return self.fitted

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Int,
        ref[y_origin] y: Int,
    ) raises -> ref[self] Self:
        self.fitted = False
        if X < 0:
            raise Error("ValueError: negative training input")
        self.seen = X
        self.seen_y = y
        self.fitted = True
        return self

    def transform(self, X: Int) raises -> Int:
        if not self.fitted:
            raise Error("NotFittedError: Shift")
        return X + self.offset

    def predict(self, X: Int) raises -> Int:
        return self.transform(X)

    def predict_proba(self, X: Int) raises -> Int:
        return self.predict(X) + 1000

    def predict_log_proba(self, X: Int) raises -> Int:
        return self.predict(X) + 2000

    def decision_function(self, X: Int) raises -> Int:
        return self.predict(X) + 3000

    def transform_table(self, X: Int) raises -> Int:
        return self.transform(X) + 1000

    def fit_transform_table(mut self, X: Int, y: Optional[Int] = None) raises -> Int:
        _ = self.fit(X, y.value())
        return self.transform_table(X)

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        return self

    def transform_output(self, X: Int) raises -> Int:
        return self.transform(X)

    def fit_transform_output(mut self, X: Int, y: Optional[Int] = None) raises -> Int:
        _ = self.fit(X, y.value())
        return self.transform_output(X)

    def score(self, X: Int, y: Int, sample_weight: Optional[Int] = None) raises -> Float64:
        return Float64(self.transform(X) + y * sample_weight.or_else(1))


struct Fused[inference_transform: Bool = True](
    SupervisedEstimator, FitTransformer, Predictor,
    TransformerMixin where inference_transform,
):
    comptime Input = Int
    comptime Target = Int
    comptime Transformed = Int
    comptime Prediction = Int
    comptime Params = Int
    var calls: Int
    def __init__(out self):
        self.calls = 0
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
        return self.calls > 0
    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Int,
        ref[y_origin] y: Int,
    ) raises -> ref[self] Self:
        raise Error("fit must not run when fit_transform exists")
    def fit_transform(mut self, X: Int, y: Optional[Int] = None) raises -> Int:
        self.calls += 1
        return X + y.value() + 100
    def transform(self, X: Int) raises -> Int where Self.inference_transform:
        return self.predict(X)

    def predict(self, X: Int) raises -> Int:
        return X + 10


struct Unsupervised[mutable_copy: Bool = False](
    UnsupervisedEstimator, TransformerMixin,
    TransformCopyRequestProvider where not mutable_copy,
    MutableTransformCopyRequestProvider where mutable_copy,
):
    comptime Input = Int
    comptime Target = Int
    comptime Transformed = Int
    comptime Params = Int
    var seen_input: Int
    var seen_y: Int
    var copy_request: MetadataRequest["copy"]
    def __init__(out self):
        self.seen_input = 0
        self.seen_y = 0
        self.copy_request = MetadataRequest["copy"]()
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
        return True
    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Int,
        y: Optional[Int] = None,
    ) raises -> ref[self] Self:
        self.seen_input = X
        self.seen_y = y.or_else(-1)
        return self
    def transform(self, X: Int) raises -> Int:
        if X < 0:
            raise Error("negative transform input")
        return X * 2

    def get_transform_request(self) -> MetadataRequest["copy"]:
        return self.copy_request.copy()

    def transform(self, X: Int, copy: Optional[Bool]) raises -> Int where not Self.mutable_copy:
        return self.transform(X) + (100 if copy.value() else 200)

    def transform(self, mut X: Int, *, copy: Optional[Bool]) raises -> Int where Self.mutable_copy:
        if copy.or_else(True):
            return self.transform(X) + 10
        X += 100
        return self.transform(X)


struct Recorder(SupervisedEstimator, Predictor):
    comptime Input = Int
    comptime Target = Int
    comptime Prediction = Int
    comptime Params = Int
    var seen: Int
    var seen_y: Int
    var fitted: Bool
    def __init__(out self):
        self.seen = 0
        self.seen_y = 0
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
    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Int,
        ref[y_origin] y: Int,
    ) raises -> ref[self] Self:
        self.fitted = False
        if y < 0:
            raise Error("ValueError: negative target")
        self.seen = X
        self.seen_y = y
        self.fitted = True
        return self
    def predict(self, X: Int) raises -> Int:
        if not self.fitted:
            raise Error("NotFittedError: Recorder")
        return X * 3 + self.seen


def through_trait[P: PredictivePipeline](pipeline: P, X: P.Input) raises -> P.Prediction:
    return pipeline.predict(X)


def check_final_transformers() raises:
    var fallback = Pipeline(Shift(2), Shift(3))
    assert_equal(fallback.fit_transform(5, 7), 10)
    assert_equal(fallback.estimator.seen, 7)
    assert_equal(fallback.estimator.seen_y, 7)
    assert_equal(fallback.transform(1), 6)

    var fused = Pipeline(Shift(), Fused())
    assert_equal(fused.fit_transform(5, 7), 114)
    assert_equal(fused.estimator.calls, 1)
    assert_equal(fused.transform(1), 13)


def fit_training[T: FitTransformer](
    mut pipe: T, X: T.Input, y: Optional[T.Target],
) raises -> T.Transformed:
    return pipe.fit_transform(X, y)


def check_training_only_final() raises:
    var pipe = make_pipeline(Shift(), Fused[False]())
    comptime Pipe = type_of(pipe)
    comptime assert conforms_to(Pipe, FitTransformer)
    comptime assert not conforms_to(Pipe, TransformerMixin)
    comptime assert not conforms_to(Pipe, TransformingPipeline)
    comptime assert not conforms_to(Pipeline[Shift, Recorder], FitTransformer)

    with assert_raises(contains="NotFittedError"):
        _ = pipe.predict(1)
    with assert_raises(contains="supervised pipeline fit_transform requires y"):
        _ = pipe.fit_transform(5)
    assert_false(pipe.transformer.fitted)
    assert_false(pipe.__sklearn_is_fitted__())
    assert_equal(pipe.estimator.calls, 0)

    var fitted = fit_training(pipe, 5, 7)
    assert_true(pipe.__sklearn_is_fitted__())
    assert_equal(pipe.estimator.calls, 1)
    var predicted = pipe.predict(1)
    var refitted = pipe.fit_transform(8, 3)
    assert_equal(pipe.estimator.calls, 2)

    var fresh = clone(pipe)
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    params.transformer = 4
    _ = fresh.set_params(params)
    var nested = Pipeline(Shift(3), fresh^)
    var nested_fitted = fit_training(nested, 5, 7)
    assert_equal(nested.estimator.estimator.calls, 1)
    assert_equal(pipe.transformer.offset, 2)
    print("training_only", fitted, predicted, refitted, nested_fitted, nested.predict(1))


def check_nested_training_copy() raises:
    var first = Unsupervised()
    first.copy_request.set("first_copy")
    var second = Unsupervised()
    second.copy_request.set("second_copy")
    var pipe = Pipeline(first^, Pipeline(second^, Recorder()))
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.fit(3, 9, metadata={"first_copy": True, "unknown": False})
    assert_equal(pipe.transformer.seen_y, 0)
    assert_false(pipe.__sklearn_is_fitted__())

    _ = pipe.fit(3, 9, metadata={"first_copy": False, "second_copy": True})
    assert_equal(pipe.transformer.seen_y, 9)
    assert_equal(pipe.estimator.transformer.seen_y, 9)
    assert_equal(pipe.estimator.estimator.seen, 512)
    _ = pipe.fit(3, 9, metadata={"second_copy": False})
    assert_equal(pipe.estimator.estimator.seen, 212)


def check_optional_training_copy() raises:
    var first = Unsupervised()
    first.copy_request.set("first_copy")
    var second = Unsupervised()
    second.copy_request.set("second_copy")
    var final = Unsupervised()
    final.copy_request.set("final_copy")
    var pipe = TransformerPipeline(first^, TransformerPipeline(second^, final^))

    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = pipe.fit(3, metadata={"first_copy": False, "final_copy": True})
    with assert_raises(contains="Pipeline.fit_transform got unexpected metadata keys"):
        _ = pipe.fit_transform(3, metadata={"first_copy": True, "unknown": False})
    pipe.estimator.transformer.copy_request = MetadataRequest["copy"]()
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit_transform(3, metadata={"first_copy": True, "copy": False})
    assert_equal(pipe.transformer.seen_y, 0)
    assert_equal(pipe.estimator.transformer.seen_y, 0)
    assert_equal(pipe.estimator.estimator.seen_y, 0)

    pipe.estimator.transformer.copy_request.set("second_copy")
    _ = pipe.fit(3, metadata={"first_copy": False, "second_copy": True})
    assert_equal(pipe.transformer.seen_y, -1)
    assert_equal(pipe.estimator.transformer.seen_y, -1)
    assert_equal(pipe.estimator.estimator.seen_y, -1)
    assert_equal(pipe.estimator.estimator.seen_input, 512)
    assert_equal(
        pipe.fit_transform(3, 9, metadata={"first_copy": False, "second_copy": True, "final_copy": False}),
        1224,
    )
    assert_equal(
        pipe.fit_transform(3, metadata={"first_copy": True, "second_copy": False, "final_copy": True}),
        924,
    )
    assert_equal(pipe.fit_transform(3, metadata=Dict[String, Bool]()), 24)
    _ = pipe.fit(3, 9, metadata={"second_copy": True})
    assert_equal(pipe.estimator.estimator.seen_y, 9)

    var prefix = Unsupervised()
    prefix.copy_request.set("inner_copy")
    var nested_prefix = TransformerPipeline(
        TransformerPipeline(prefix^, Unsupervised()), Unsupervised(),
    )
    assert_equal(nested_prefix.fit_transform(3, metadata={"inner_copy": False}), 824)


def check_nested_fit_transform_copy() raises:
    var first = Unsupervised()
    first.copy_request.set("first_copy")
    var second = Unsupervised()
    second.copy_request.set("second_copy")
    var pipe = Pipeline(first^, Pipeline(second^, Fused[False]()))
    with assert_raises(contains="supervised pipeline fit_transform requires y"):
        _ = pipe.fit_transform(3, metadata={"first_copy": True})
    with assert_raises(contains="Pipeline.fit_transform got unexpected metadata keys"):
        _ = pipe.fit_transform(3, 9, metadata={"first_copy": True, "unknown": False})
    pipe.estimator.transformer.copy_request = MetadataRequest["copy"]()
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit_transform(3, 9, metadata={"first_copy": True, "copy": False})
    assert_equal(pipe.transformer.seen_y, 0)
    assert_equal(pipe.estimator.estimator.calls, 0)

    pipe.estimator.transformer.copy_request.set("second_copy")
    assert_equal(pipe.fit_transform(3, 9, metadata={"first_copy": False, "second_copy": True}), 621)
    assert_equal(pipe.fit_transform(3, 9, metadata={"first_copy": True, "second_copy": False}), 521)
    assert_equal(pipe.fit_transform(3, 9, metadata=Dict[String, Bool]()), 121)
    assert_equal(pipe.transformer.seen_y, 9)
    assert_equal(pipe.estimator.transformer.seen_y, 9)
    assert_equal(pipe.estimator.estimator.calls, 3)

    var prefix = Unsupervised()
    prefix.copy_request.set("inner_copy")
    var nested_prefix = Pipeline(Pipeline(prefix^, Shift()), Shift())
    assert_equal(nested_prefix.fit_transform(3, 9, metadata={"inner_copy": False}), 210)
    _ = nested_prefix.fit(3, 9, metadata={"inner_copy": True})
    assert_equal(nested_prefix.estimator.seen, 108)


def check_nested_training_output_copy() raises:
    var first = Unsupervised()
    first.copy_request.set("first_copy")
    var pipe = Pipeline(first^, Pipeline(Unsupervised(), Shift()))
    with assert_raises(contains="supervised pipeline fit_transform_table requires y"):
        _ = pipe.fit_transform_table(3, metadata={"first_copy": True})
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = pipe.fit_transform_table(3, 9, metadata={"first_copy": True, "unknown": False})
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit_transform_output(3, 9, metadata={"first_copy": True, "copy": False})
    assert_equal(pipe.transformer.seen_y, 0)
    assert_equal(pipe.estimator.transformer.seen_y, 0)
    assert_false(pipe.estimator.estimator.fitted)

    pipe.estimator.transformer.copy_request.set("second_copy")
    assert_equal(pipe.fit_transform_table(3, 9, metadata={"first_copy": False, "second_copy": True}), 1514)
    assert_equal(pipe.fit_transform_output(3, 9, metadata={"first_copy": True, "second_copy": False}), 414)
    assert_equal(pipe.estimator.estimator.seen_y, 9)
    assert_equal(pipe.fit_transform_table(3, 9, metadata=Dict[String, Bool]()), 1014)
    assert_equal(pipe.fit_transform_output(3, 9, metadata=Dict[String, Bool]()), 14)


def check_nested_score_copy() raises:
    var pipe = Pipeline(Unsupervised(), Pipeline(Unsupervised(), Shift()))
    _ = pipe.fit(5, 7)
    pipe.transformer.copy_request.set(True)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.score(5, 7, copy_metadata={"copy": False})
    with assert_raises(contains="TypeError: Pipeline.score"):
        _ = pipe.score(5, 7, copy_metadata={"copy": False, "unknown": True})
    pipe.transformer.copy_request.set(String("outer_copy"))
    pipe.estimator.transformer.copy_request.set(String("inner_copy"))
    assert_equal(pipe.score(5, 7, copy_metadata={"outer_copy": False}), 429.0)
    assert_equal(pipe.score(5, 7, copy_metadata={"inner_copy": False}), 229.0)
    assert_equal(
        pipe.score(5, 7, sample_weight=3, copy_metadata={"outer_copy": False, "inner_copy": True}),
        543.0,
    )
    with assert_raises(contains="TypeError: Pipeline.score"):
        _ = pipe.score(5, 7, copy_metadata={"inner_copy": False, "unknown": True})
    pipe.estimator.transformer.copy_request.set(String("outer_copy"))
    assert_equal(pipe.score(5, 7, copy_metadata={"outer_copy": False}), 629.0)

    var inner_only = Pipeline(Shift(), Pipeline(Unsupervised(), Shift()))
    _ = inner_only.fit(5, 7)
    inner_only.estimator.transformer.copy_request.set(True)
    assert_equal(inner_only.score(5, 7, copy_metadata={"copy": False}), 223.0)

    var mutable_step = Unsupervised[True]()
    mutable_step.copy_request.set(String("mutable_copy"))
    var predictor = Pipeline(Shift(), Pipeline(FrozenEstimator(mutable_step^), Shift()))
    _ = predictor.fit(5, 7)
    var query = 5
    assert_equal(predictor.predict(query), 16)
    assert_equal(predictor.predict(query, metadata={"mutable_copy": True}), 26)
    assert_equal(predictor.predict(query, metadata={"mutable_copy": False}), 216)
    assert_equal(
        predictor.score(query, 7, sample_weight=3, copy_metadata={"mutable_copy": False}),
        237.0,
    )
    assert_equal(query, 5)


def check_nested_inference_copy() raises:
    var pipe = Pipeline(Unsupervised(), Pipeline(Unsupervised(), Shift()))
    with assert_raises(contains="NotFittedError"):
        _ = pipe.predict_proba(5, metadata={"copy": False})
    _ = pipe.fit(5, 7)
    pipe.transformer.copy_request.set(True)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.predict_log_proba(-1, metadata={"copy": False})
    with assert_raises(contains="Pipeline.decision_function got unexpected metadata keys"):
        _ = pipe.decision_function(-1, metadata={"copy": False, "unknown": True})

    pipe.transformer.copy_request.set(String("outer_copy"))
    pipe.estimator.transformer.copy_request.set(String("inner_copy"))
    var both = {"outer_copy": False, "inner_copy": True}
    assert_equal(pipe.predict(5, metadata=both), 522)
    assert_equal(pipe.predict_proba(5, metadata=both), 1522)
    assert_equal(pipe.predict_log_proba(5, metadata=both), 2522)
    assert_equal(pipe.decision_function(5, metadata=both), 3522)
    assert_equal(pipe.predict_proba(5, metadata={"outer_copy": False}), 1422)
    assert_equal(pipe.predict_log_proba(5, metadata={"inner_copy": False}), 2222)
    assert_equal(pipe.decision_function(5, metadata=Dict[String, Bool]()), 3022)

    pipe.estimator.transformer.copy_request.set(String("outer_copy"))
    assert_equal(pipe.predict_proba(5, metadata={"outer_copy": False}), 1622)
    assert_equal(pipe.predict_log_proba(5, metadata={"outer_copy": False}), 2622)
    assert_equal(pipe.decision_function(5, metadata={"outer_copy": False}), 3622)

    var inner_only = Pipeline(Shift(2), Pipeline(Unsupervised(), Shift()))
    _ = inner_only.fit(5, 7)
    inner_only.estimator.transformer.copy_request.set(True)
    assert_equal(inner_only.predict_proba(5, metadata={"copy": False}), 1216)
    assert_equal(inner_only.predict_log_proba(5, metadata={"copy": False}), 2216)
    assert_equal(inner_only.decision_function(5, metadata={"copy": False}), 3216)

    var mutable_step = Unsupervised[True]()
    mutable_step.copy_request.set("middle_copy")
    var mutable_tail = Pipeline(Unsupervised(), Pipeline(FrozenEstimator(mutable_step^), Shift()))
    _ = mutable_tail.fit(5, 7)
    mutable_tail.transformer.copy_request.set("first_copy")
    var query = 5
    var copy = {"middle_copy": True}
    var in_place = {"middle_copy": False}
    assert_equal(mutable_tail.predict_proba(query, metadata=copy), 1032)
    assert_equal(mutable_tail.predict_log_proba(query, metadata=copy), 2032)
    assert_equal(mutable_tail.decision_function(query, metadata=copy), 3032)
    assert_equal(mutable_tail.predict_proba(query, metadata=in_place), 1222)
    assert_equal(mutable_tail.predict_log_proba(query, metadata=in_place), 2222)
    assert_equal(mutable_tail.decision_function(query, metadata=in_place), 3222)
    assert_equal(mutable_tail.decision_function(query, metadata={"first_copy": False}), 3422)
    with assert_raises(contains="Pipeline.predict_proba got unexpected metadata keys"):
        _ = mutable_tail.estimator.predict_proba(query, metadata=in_place)
    assert_equal(query, 5)

    var unset = Pipeline(Unsupervised(), Pipeline(FrozenEstimator(Unsupervised[True]()), Shift()))
    _ = unset.fit(5, 7)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset.predict_log_proba(-1, metadata={"copy": False})


def check_nested_projection_copy() raises:
    var pipe = Pipeline(Unsupervised(), Pipeline(Unsupervised(), Shift()))
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform(5, metadata={"copy": False})
    _ = pipe.fit(5, 7)
    pipe.transformer.copy_request.set(True)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.transform(5, metadata={"copy": False})
    with assert_raises(contains="TypeError: Pipeline.transform"):
        _ = pipe.transform(5, metadata={"copy": False, "unknown": True})
    pipe.estimator.transformer.copy_request.set(False)
    assert_equal(pipe.transform(5, metadata={"copy": False}), 422)

    pipe.transformer.copy_request.set(String("outer_copy"))
    pipe.estimator.transformer.copy_request.set(String("inner_copy"))
    assert_equal(pipe.transform(5, metadata={"outer_copy": False}), 422)
    assert_equal(pipe.transform(5, metadata={"inner_copy": False}), 222)
    assert_equal(pipe.transform(5, metadata={"outer_copy": False, "inner_copy": True}), 522)
    assert_equal(pipe.transform(5, metadata=Dict[String, Bool]()), pipe.transform(5))
    pipe.estimator.transformer.copy_request.set(String("outer_copy"))
    assert_equal(pipe.transform(5, metadata={"outer_copy": False}), 622)

    var inner_only = Pipeline(Shift(), Pipeline(Unsupervised(), Shift()))
    _ = inner_only.fit(5, 7)
    inner_only.estimator.transformer.copy_request.set(True)
    assert_equal(inner_only.transform(5, metadata={"copy": False}), 216)


def check_nested_labeled_projection_copy() raises:
    var pipe = Pipeline(Unsupervised(), Pipeline(Unsupervised(), Shift()))
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_table(5, metadata={"copy": False})
    _ = pipe.fit(5, 7)
    pipe.transformer.copy_request.set(True)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.transform_table(5, metadata={"copy": False})
    with assert_raises(contains="TypeError: Pipeline.transform_table"):
        _ = pipe.transform_table(5, metadata={"copy": False, "unknown": True})
    pipe.estimator.transformer.copy_request.set(False)
    assert_equal(pipe.transform_table(5, metadata={"copy": False}), 1422)

    pipe.transformer.copy_request.set(String("outer_copy"))
    pipe.estimator.transformer.copy_request.set(String("inner_copy"))
    assert_equal(pipe.transform_table(5, metadata={"outer_copy": False}), 1422)
    assert_equal(pipe.transform_table(5, metadata={"inner_copy": False}), 1222)
    assert_equal(pipe.transform_table(5, metadata={"outer_copy": False, "inner_copy": True}), 1522)
    assert_equal(pipe.transform_table(5, metadata=Dict[String, Bool]()), pipe.transform_table(5))
    pipe.estimator.transformer.copy_request.set(String("outer_copy"))
    assert_equal(pipe.transform_table(5, metadata={"outer_copy": False}), 1622)

    var inner_only = Pipeline(Shift(), Pipeline(Unsupervised(), Shift()))
    _ = inner_only.fit(5, 7)
    inner_only.estimator.transformer.copy_request.set(True)
    assert_equal(inner_only.transform_table(5, metadata={"copy": False}), 1216)

    var mutable_tail = Pipeline(Unsupervised(), Pipeline(Unsupervised[True](), Shift()))
    _ = mutable_tail.fit(5, 7)
    mutable_tail.estimator.transformer.copy_request.set("inner_copy")
    assert_equal(mutable_tail.transform_table(5, metadata={"inner_copy": True}), 1032)
    assert_equal(mutable_tail.transform_table(5, metadata={"inner_copy": False}), 1222)
    with assert_raises(contains="unexpected metadata keys"):
        _ = mutable_tail.estimator.transform_table(5, metadata={"inner_copy": False})


def check_copy_in_transformer_prefix() raises:
    var prefix = make_pipeline(Unsupervised(), Unsupervised())
    var pipe = Pipeline(prefix^, Shift())
    _ = pipe.fit(5, 7)
    pipe.transformer.transformer.copy_request.set(String("first_copy"))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.predict(-1, metadata={"copy": False})
    pipe.transformer.estimator.copy_request.set(String("second_copy"))
    var requests = {"first_copy": False, "second_copy": True}
    assert_equal(pipe.predict(5, metadata=requests), 522)
    assert_equal(pipe.predict_proba(5, metadata=requests), 1522)
    assert_equal(pipe.predict_log_proba(5, metadata=requests), 2522)
    assert_equal(pipe.decision_function(5, metadata=requests), 3522)
    assert_equal(pipe.score(5, 7, sample_weight=3, copy_metadata=requests), 543.0)
    assert_equal(pipe.transform_table(5, metadata=requests), 1522)
    with assert_raises(contains="Pipeline.score got unexpected metadata keys"):
        _ = pipe.score(-1, 7, copy_metadata={"first_copy": False, "unknown": True})
    pipe.transformer.estimator.copy_request.set(String("first_copy"))
    assert_equal(pipe.predict(5, metadata={"first_copy": False}), 622)


def check_mutable_output_projection() raises:
    var middle = Unsupervised[True]()
    middle.copy_request.set(String("middle_copy"))
    var pipe = Pipeline(Unsupervised(), Pipeline(FrozenEstimator(middle^), Shift()))
    pipe.transformer.copy_request.set(String("first_copy"))
    _ = pipe.fit(5, 7)
    var query = 5
    assert_equal(pipe.transform_output(query), 22)
    assert_equal(pipe.transform_output(query, metadata={"middle_copy": True}), 32)
    assert_equal(pipe.transform_output(query, metadata={"middle_copy": False}), 222)
    assert_equal(pipe.transform_output(
        query, metadata={"first_copy": True, "middle_copy": False},
    ), 422)
    assert_equal(query, 5)
    with assert_raises(contains="TypeError: Pipeline.transform_output"):
        _ = pipe.transform_output(-1, metadata={"middle_copy": False, "unknown": True})
    with assert_raises(contains="TypeError: Pipeline.transform_output"):
        _ = pipe.estimator.transform_output(query, metadata={"middle_copy": False})

    var unset = Pipeline(Shift(), Pipeline(Unsupervised[True](), Shift()))
    _ = unset.fit(5, 7)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset.transform_output(-5, metadata={"copy": False})


def main() raises:
    check_nested_training_copy()
    check_optional_training_copy()
    check_nested_fit_transform_copy()
    check_nested_training_output_copy()
    check_final_transformers()
    check_training_only_final()
    check_nested_score_copy()
    check_nested_inference_copy()
    check_copy_in_transformer_prefix()
    check_nested_projection_copy()
    check_nested_labeled_projection_copy()
    check_mutable_output_projection()
    var routed = Pipeline(Unsupervised(), Shift())
    with assert_raises(contains="NotFittedError"):
        _ = routed.score(5, 7, copy_metadata={"copy": False})
    _ = routed.fit(5, 7)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = routed.score(5, 7, copy_metadata={"copy": False})
    routed.transformer.copy_request.set(False)
    with assert_raises(contains="TypeError: Pipeline.score"):
        _ = routed.score(5, 7, copy_metadata={"copy": False})
    routed.transformer.copy_request.set(True)
    assert_equal(routed.transform(5, metadata={"copy": True}), 112)
    assert_equal(routed.predict(5, metadata={"copy": True}), 112)
    assert_equal(routed.score(5, 7, copy_metadata={"copy": True}), 119.0)
    routed.transformer.copy_request.set(String("scaler_copy"))
    assert_equal(routed.transform(5, metadata={"scaler_copy": False}), 212)
    assert_equal(routed.predict(5, metadata={"scaler_copy": False}), 212)
    assert_equal(routed.score(5, 7, sample_weight=3, copy_metadata={"scaler_copy": False}), 233.0)
    with assert_raises(contains="TypeError: Pipeline.score"):
        _ = routed.score(5, 7, copy_metadata={"scaler_copy": False, "unknown": True})
    assert_equal(routed.transform(5, metadata=Dict[String, Bool]()), 12)
    assert_equal(routed.predict(5, metadata=Dict[String, Bool]()), 12)
    assert_equal(routed.score(5, 7, copy_metadata=Dict[String, Bool]()), 19.0)
    var prefix = Unsupervised()
    prefix.copy_request.set(String("scaler_copy"))
    var frozen_routed = Pipeline(FrozenEstimator(prefix^), Shift())
    _ = frozen_routed.fit(5, 7)
    assert_equal(frozen_routed.predict(5, metadata={"scaler_copy": True}), 112)
    assert_equal(frozen_routed.predict(5, metadata={"scaler_copy": False}), 212)
    var pipe = Pipeline(Shift(), Recorder(), transformer_name="shift", estimator_name="record")
    comptime assert not conforms_to(type_of(pipe), Copyable)
    with assert_raises():
        _ = pipe.predict(1)
    _ = pipe.fit(5, 7)
    assert_equal(pipe.transformer.seen, 5)
    assert_equal(pipe.transformer.seen_y, 7)
    assert_equal(pipe.estimator.seen, 7)
    assert_equal(pipe.estimator.seen_y, 7)
    assert_equal(pipe.predict(1), 16)
    assert_equal(through_trait(pipe, 1), 16)
    print("fallback", pipe.estimator.seen, pipe.estimator.seen_y, pipe.predict(1))
    var independent = clone(pipe)
    assert_false(independent.__sklearn_is_fitted__())
    assert_false(independent.transformer.fitted)
    assert_equal(independent.transformer_name, "shift")
    var params = independent.get_params()
    params.transformer = 4
    _ = independent.set_params(params)
    _ = independent.fit(5, 7)
    assert_equal(independent.predict(1), 24)
    print("clone", independent.predict(1), pipe.predict(1))
    assert_equal(pipe.predict(1), 16)
    _ = pipe.fit(8, 3)
    assert_equal(pipe.estimator.seen, 10)
    # The fitted query follows the final estimator, even when a prefix fit fails.
    with assert_raises():
        _ = pipe.fit(-1, 3)
    assert_true(pipe.__sklearn_is_fitted__())
    print("prefix_failure", Int(pipe.__sklearn_is_fitted__()))
    with assert_raises():
        _ = pipe.predict(1)
    with assert_raises():
        _ = pipe.fit(5, -1)
    assert_false(pipe.__sklearn_is_fitted__())
    assert_true(pipe.transformer.fitted)
    print("final_failure", Int(pipe.__sklearn_is_fitted__()), Int(pipe.transformer.fitted))
    var fused = Pipeline(Fused(), Recorder())
    _ = fused.fit(5, 7)
    assert_equal(fused.transformer.calls, 1)
    assert_equal(fused.estimator.seen, 112)
    assert_equal(fused.predict(1), 145)
    print("fused", fused.transformer.calls, fused.estimator.seen, fused.predict(1))
    var unsupervised = Pipeline(Unsupervised(), Recorder())
    _ = unsupervised.fit(5, 7)
    assert_equal(unsupervised.transformer.seen_y, 7)
    assert_equal(unsupervised.estimator.seen, 10)
    print("unsupervised", unsupervised.transformer.seen_y, unsupervised.estimator.seen)
    var nested = Pipeline(Shift(2), Pipeline(Shift(4), Recorder()))
    _ = nested.fit(5, 7)
    assert_equal(nested.estimator.estimator.seen, 11)
    assert_equal(nested.predict(1), 32)
    print("nested", nested.estimator.estimator.seen, nested.predict(1))
    with assert_raises():
        _ = Pipeline(Shift(), Recorder(), transformer_name="same", estimator_name="same")
    with assert_raises():
        _ = Pipeline(Shift(), Recorder(), transformer_name="memory")
    params.transformer_name = params.estimator_name
    with assert_raises():
        _ = independent.set_params(params)
    assert_equal(independent.transformer_name, "shift")
    print("Sequential execution, clone, refit, dispatch and failure contracts passed")
