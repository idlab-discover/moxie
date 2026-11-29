"""Owned composition plumbing; no Pipeline or FeatureUnion execution engine."""
# Name/mode semantics adapted from scikit-learn pipeline.py/metaestimators.py.
# Copyright the scikit-learn developers; BSD-3-Clause, see LICENSES/scikit-learn.txt.
from numojo import NDArray
from std.collections import Set
from std.iter import downcast
from moxie.base import (
    BaseEstimator, DecisionFunction, FitTransformer, InputEstimator, InverseTransformer, LabeledTransform,
    LogProbabilityPredictor, ProbabilityPredictor, Predictor, TransformerMixin,
    TransformOutputProvider, clone,
)
from moxie.metadata_routing import (
    FitTransformWeightRouter, MetadataRequest, MutableTransformCopyRequestProvider,
    SampleWeightRequest, TransformCopyRequestProvider,
)
from moxie.utils.validation import check_is_fitted


def validate_names(names: List[String], reserved: List[String]) raises:
    for i in range(len(names)):
        if "__" in names[i]:
            raise Error("ValueError: step names must not contain __")
        for key in reserved:
            if names[i] == key:
                raise Error("ValueError: step name conflicts with constructor parameter")
        for j in range(i):
            if names[i] == names[j]:
                raise Error("ValueError: step names must be unique")


def resolve_step(names: List[String], name: String) raises -> Int:
    for i in range(len(names)):
        if names[i] == name:
            return i
    raise Error("ValueError: unknown step name")


struct StepMode:
    comptime estimator = 0
    comptime passthrough = 1
    comptime drop = 2


def validate_mode(mode: Int, *, union: Bool = False) raises:
    if mode == StepMode.estimator or mode == StepMode.passthrough:
        return
    if union and mode == StepMode.drop:
        return
    raise Error("ValueError: unsupported step mode")


trait CompositionStep(BaseEstimator, Deinitable):
    """Stored native steps have destructible constructor parameter records."""
    comptime Params: Copyable & Deinitable


struct NamedStep[E: CompositionStep](CompositionStep):
    """Move-owned estimator leaf. Name is container configuration, not E.Params."""
    comptime Params = Self.E.Params
    var name: String
    var estimator: Self.E

    def __init__(out self, name: String, var estimator: Self.E) raises:
        if "__" in name:
            raise Error("ValueError: step names must not contain __")
        self.name = name
        self.estimator = estimator^

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.estimator.get_params(deep)

    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _ = self.estimator.set_params(params)
        return self

    def set_named_params(mut self, name: String, params: Self.Params) raises:
        if name != self.name:
            raise Error("ValueError: unknown step name")
        _ = self.set_params(params)

    def replace(mut self, var estimator: Self.E):
        self.estimator = estimator^

    def __sklearn_clone__(self) raises -> Self:
        return Self(self.name, clone(self.estimator))

    def __sklearn_is_fitted__(self) -> Bool:
        return self.estimator.__sklearn_is_fitted__()


@fieldwise_init
struct PairParams[A: Copyable & Deinitable, B: Copyable & Deinitable](Copyable, Movable):
    var first: Self.A
    var second: Self.B


struct StepPair[A: CompositionStep, B: CompositionStep](CompositionStep):
    """Recursive heterogeneous product; execution order belongs to its consumer."""
    comptime Params = PairParams[Self.A.Params, Self.B.Params]
    var first: Self.A
    var second: Self.B

    def __init__(out self, var first: Self.A, var second: Self.B):
        self.first = first^
        self.second = second^

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        var first: Self.A.Params = self.first.get_params(deep)
        var second: Self.B.Params = self.second.get_params(deep)
        return Self.Params(first^, second^)

    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _ = self.first.set_params(params.first)
        _ = self.second.set_params(params.second)
        return self

    def __sklearn_clone__(self) raises -> Self:
        var first: Self.A = clone(self.first)
        var second: Self.B = clone(self.second)
        return Self(first^, second^)

    def __sklearn_is_fitted__(self) -> Bool:
        return self.first.__sklearn_is_fitted__() and self.second.__sklearn_is_fitted__()


def require_nonempty_pipeline(count: Int) raises:
    if count <= 0:
        raise Error("ValueError: the pipeline is empty")


def check_union_rows(expected: Int, actual: Int) raises:
    if expected < 0 or actual != expected:
        raise Error("ValueError: union branches must preserve sample count")


trait _InferenceCopyRoutingPipeline(InputEstimator):
    def _resolve_inference_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        ...


trait _ProbabilityCopyRoutingPipeline(ProbabilityPredictor):
    def predict_proba(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Probabilities:
        ...

    def _predict_proba_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Probabilities:
        ...


trait _LogProbabilityCopyRoutingPipeline(LogProbabilityPredictor):
    def predict_log_proba(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Probabilities:
        ...

    def _predict_log_proba_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Probabilities:
        ...


trait _DecisionCopyRoutingPipeline(DecisionFunction):
    def decision_function(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Decision:
        ...

    def _decision_function_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Decision:
        ...


trait _PredictCopyRoutingPipeline(Predictor):
    def predict(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Prediction:
        ...

    def _resolve_predict_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        ...

    def _predict_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Prediction:
        ...

    def _predict_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Prediction:
        ...


trait _InverseCopyRoutingPipeline(InverseTransformer):
    def inverse_transform(
        self, X: Self.Transformed, *, metadata: Dict[String, Bool],
    ) raises -> Self.Input:
        ...

    def _resolve_inverse_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        ...

    def _inverse_with_copy(
        self, X: Self.Transformed, mut requests: List[Optional[Bool]],
    ) raises -> Self.Input:
        ...


trait _ProjectionCopyRoutingPipeline(TransformerMixin):
    # Both passes visit request-bearing children in execution order, including nested children.
    def _resolve_projection_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        ...

    def _project_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed:
        ...

    def _project_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed:
        ...


trait _ProjectionCopyPipeline(_ProjectionCopyRoutingPipeline):
    def transform(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Transformed:
        ...

    def transform_inplace(
        self, mut X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Transformed:
        ...


trait _LabeledProjectionCopyRoutingPipeline(LabeledTransform):
    def _resolve_labeled_projection_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        ...

    def _project_table_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.LabeledOutput:
        ...

    def _project_mutable_table_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.LabeledOutput:
        ...


trait _OutputProjectionCopyRoutingPipeline(TransformOutputProvider):
    def _resolve_output_projection_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        ...

    def _project_output_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.TransformOutput:
        ...

    def _project_output_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.TransformOutput:
        ...


trait _LabeledProjectionCopyPipeline(_LabeledProjectionCopyRoutingPipeline):
    def transform_table(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.LabeledOutput:
        ...

    def transform_table_inplace(
        self, mut X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.LabeledOutput:
        ...


trait _OutputProjectionCopyPipeline(_OutputProjectionCopyRoutingPipeline):
    def transform_output(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.TransformOutput:
        ...

    def transform_output_inplace(
        self, mut X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.TransformOutput:
        ...


trait _TrainingCopyRouter(FitTransformer):
    # Resolve and consume requests in the same execution order.
    def _resolve_training_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool: ...

    def _fit_transform_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed: ...


trait _TrainingCopyWeightRouter(_TrainingCopyRouter, FitTransformWeightRouter):
    def _fit_transform_with_copy_and_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target],
        metadata: Dict[String, W],
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.Transformed: ...


def _fit_transform_with_training_copy[
    E: _TrainingCopyRouter, T: Copyable & Deinitable,
](
    mut estimator: E, X: E.Input, y: Optional[T],
    requests: List[Optional[Bool]], mut index: Int,
) raises -> E.Transformed:
    comptime if E.Target == T:
        return estimator._fit_transform_with_copy(
            X, rebind[Optional[E.Target]](y), requests, index,
        )
    else:
        var none = Optional[downcast[E.Target, Movable & Deinitable]](None)
        return estimator._fit_transform_with_copy(
            X, rebind[Optional[E.Target]](none), requests, index,
        )


def _fit_transform_weight_router[E: FitTransformWeightRouter, W: Copyable & Deinitable](
    mut step: E, X: E.Input, y: Optional[E.Target], metadata: Dict[String, W],
    copy_requests: List[Optional[Bool]], mut copy_index: Int,
) raises -> E.Transformed:
    comptime if conforms_to(E, _TrainingCopyWeightRouter):
        if len(copy_requests) > 0:
            return step._fit_transform_with_copy_and_weights(X, y, metadata, copy_requests, copy_index)
    elif conforms_to(E, _TrainingCopyRouter):
        if len(copy_requests) > 0:
            raise Error("TypeError: pipeline step must support joint training copy and sample-weight routing")
    return step.fit_transform_with_routed_weights(X, y, metadata)


def _resolve_fit_weight[W: Copyable & Deinitable](
    request: SampleWeightRequest, metadata: Dict[String, W], mut used: Set[String],
    mut keys: List[Optional[String]],
) -> Bool:
    if "sample_weight" in metadata and request.value().isa[NoneType]():
        # Count the key as recognized so unexpected keys take precedence.
        used.add("sample_weight")
        keys.append(None)
        return True
    var key = request.requested_name()
    if key and key.value() in metadata:
        used.add(key.value())
        keys.append(key^)
        return False
    keys.append(None)
    return False


def _validate_copy_metadata(
    method: String, supplied: Int, accepted: Int, unset: Bool, *, owner: String = "Pipeline",
) raises:
    if supplied != accepted:
        raise Error(t"TypeError: {owner}.{method} got unexpected metadata keys")
    if unset:
        raise Error("UnsetMetadataPassedError: copy was not requested")


def _resolve_copy_request(
    request: MetadataRequest["copy"], metadata: Dict[String, Bool],
    mut accepted: Set[String], mut requests: List[Optional[Bool]],
) raises -> Bool:
    # Validate all supplied keys before reporting an unset request.
    if "copy" in metadata and request.value().isa[NoneType]():
        accepted.add("copy")
        requests.append(None)
        return True
    var copy = request.route(metadata)
    if copy:
        accepted.add(request.requested_name().value())
    requests.append(copy)
    return False


def _has_independent_dense_copy[Input: AnyType]() -> Bool:
    return Input == NDArray[DType.float32] or Input == NDArray[DType.float64]


def _resolve_projection_step[Step: TransformerMixin, //, mutable_input: Bool = False](
    step: Step, metadata: Dict[String, Bool], mut accepted: Set[String],
    mut requests: List[Optional[Bool]],
) raises -> Bool:
    comptime if conforms_to(Step, _ProjectionCopyRoutingPipeline):
        return step._resolve_projection_copy[mutable_input](metadata, accepted, requests)
    elif conforms_to(Step, TransformCopyRequestProvider):
        return _resolve_copy_request(
            step.get_transform_request(), metadata, accepted, requests,
        )
    elif conforms_to(Step, MutableTransformCopyRequestProvider) and (
        mutable_input or _has_independent_dense_copy[Step.Input]()
    ):
        return _resolve_copy_request(
            step.get_transform_request(), metadata, accepted, requests,
        )
    else:
        return False


def _project_step_with_copy[Step: TransformerMixin](
    step: Step, X: Step.Input, requests: List[Optional[Bool]], mut index: Int,
) raises -> Step.Transformed:
    comptime if conforms_to(Step, _ProjectionCopyRoutingPipeline):
        check_is_fitted(step)
        return step._project_with_copy(X, requests, index)
    elif conforms_to(Step, TransformCopyRequestProvider):
        var copy = requests[index]
        index += 1
        if copy:
            return step.transform(X, copy=copy)
    elif conforms_to(Step, MutableTransformCopyRequestProvider) and (
        _has_independent_dense_copy[Step.Input]()
    ):
        var copy = requests[index]
        index += 1
        if copy:
            comptime dtype = (
                DType.float32 if Step.Input == NDArray[DType.float32] else DType.float64
            )
            # The public entry point borrows X, so only the workspace can be mutated.
            var workspace = rebind[NDArray[dtype]](X).copy()
            return step.transform(rebind[Step.Input](workspace), copy=copy)
    return step.transform(X)
