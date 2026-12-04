# Adapted from scikit-learn pipeline.py; BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Typed two-stage composition, using existing estimator capabilities."""
from numojo import Item, NDArray
from std.collections import Set
from std.iter import downcast
from moxie.utils.validation import InputFeatureCount
from moxie.frozen._base import FrozenEstimatorAPI
from moxie.base import (
    SampleWeightEstimator,
    TargetEstimator,
    TransformEstimator,
    BaseEstimator, InputEstimator, SupervisedEstimator, UnsupervisedEstimator, Predictor,
    TransformerMixin, FitTransformer, LabeledTransform, LabeledTransformer,
    ConfigurableTransformOutput, TransformOutputProvider,
    InverseTransformer, SupervisedScorer, ClassifierMixin, RegressorMixin, clone,
    ProbabilityAvailability, ProbabilityPredictor, LogProbabilityPredictor, DecisionFunction, SampleScorer,
    ClassifierClasses, NumericClassifierClasses, WeightedFitTransformer,
    WeightedSupervisedEstimator, WeightedUnsupervisedEstimator,
    ClusterIdentity, ClusterMixin, DensityMixin, FitPredictor, OutlierMixin,
    UnsupervisedScorer, WeightedUnsupervisedScorer,
)
from moxie.pipeline._composition import (
    validate_names, _PredictCopyRoutingPipeline, _ProjectionCopyPipeline, _ProjectionCopyRoutingPipeline, _TrainingCopyRouter,
    _fit_transform_with_training_copy, _has_independent_dense_copy,
    _project_step_with_copy, _resolve_copy_request, _resolve_projection_step,
    _validate_copy_metadata, _TrainingCopyWeightRouter, _fit_transform_weight_router,
    _resolve_fit_weight,
    _InferenceCopyRoutingPipeline, _ProbabilityCopyRoutingPipeline,
    _LogProbabilityCopyRoutingPipeline, _DecisionCopyRoutingPipeline,
    _InverseCopyRoutingPipeline,
    _LabeledProjectionCopyPipeline,
    _OutputProjectionCopyPipeline,
    _LabeledProjectionCopyRoutingPipeline, _OutputProjectionCopyRoutingPipeline,
)
from moxie.pipeline._contracts import (
    FlatPipelineSlice, FlatPipelineSteps, PipelineEstimator, PipelineSteps,
    PredictivePipeline, SliceablePipeline, TransformingPipeline,
    _ConfigurablePipelineSteps, _PassthroughStep, _set_flat_step_params, _set_named_step_params,
)
from moxie.pipeline._union import UnionFeatureNames, UnionInputFeatures
from moxie.metadata_routing import (
    FitMetadataRequestProvider, FitPredictWeightRequestProvider,
    FitGroupsRequestProvider, FitGroupsWeightRouter, FitScoreMetadataRequestProvider,
    FitTransformGroupsRequestProvider, GroupsRequest,
    FitTransformProjectionWeightRouter,
    FitTransformWeightRouter,
    FitWeightRouter, MetadataRequest,
    InverseTransformCopyRequestProvider, MutableTransformCopyRequestProvider,
    MutableTransformOutputCopyRequest,
    MutableTransformTableCopyRequest,
    PredictCopyRequestProvider,
    SampleWeightRequest, ScoreMetadataRequestProvider, TransformCopyRequestProvider,
    TransformOutputCopyRequest, TransformTableCopyRequest,
    UnsupervisedFitWeightRouter,
)
from moxie.utils.validation import check_is_fitted


@fieldwise_init
struct PipelineParams[P: Copyable & Deinitable, E: Copyable & Deinitable](Copyable, Movable):
    var transformer_name: String
    var estimator_name: String
    var transformer: Self.P
    var estimator: Self.E


struct Passthrough[Data: Copyable & Deinitable, Y: Movable & Deinitable = Data](
    Copyable, UnsupervisedEstimator, FitTransformer, InverseTransformer,
    UnionFeatureNames, _PassthroughStep,
):
    """A stateless pipeline step that returns a copy of its input."""

    comptime Input = Self.Data
    comptime Transformed = Self.Data
    comptime Target = Self.Y
    comptime Params = NoneType

    def __init__(out self):
        pass

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return None

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self()

    def __sklearn_is_fitted__(self) -> Bool:
        return True

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        return self

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        return X.copy()

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        return X.copy()

    def inverse_transform(self, X: Self.Transformed) raises -> Self.Input:
        return X.copy()

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        if not input_features:
            raise Error("ValueError: passthrough needs explicit input feature names")
        return input_features.value().copy()


def _fit_transform[P: TransformerMixin, T: Copyable & Deinitable](
    mut step: P, X: P.Input, y: T,
) raises -> P.Transformed:
    """Prefer fit_transform; otherwise fit then transform, like sklearn.

    sklearn passes y to every step and unsupervised steps ignore it. An
    unsupervised step whose target type differs from the final estimator's
    (e.g. StandardScaler before SVC) therefore receives y=None.
    """
    comptime if conforms_to(P, FitTransformer):
        comptime if P.Target != T and conforms_to(P, UnsupervisedEstimator):
            var none = Optional[downcast[P.Target, Movable & Deinitable]](None)
            return step.fit_transform(X, rebind[Optional[P.Target]](none))
        else:
            comptime assert P.Target == T, "pipeline target types must match"
            var target = Optional[T](y.copy())
            return step.fit_transform(X, rebind[Optional[P.Target]](target))
    else:
        _fit_transform_fallback_step(step, X, y)
        return step.transform(X)


def _fit_transform_fallback_step[P: TransformerMixin, T: Copyable & Deinitable](
    mut step: P, X: P.Input, y: T,
) raises:
    comptime if conforms_to(P, FrozenEstimatorAPI):
        # Frozen fit only checks fitted state. Its original target is unused.
        check_is_fitted(step)
    elif conforms_to(P, SupervisedEstimator):
        comptime assert P.Target == T, "pipeline target types must match"
        _ = step.fit(X, rebind[P.Target](y))
    elif conforms_to(P, UnsupervisedEstimator):
        comptime if P.Target != T:
            var none = Optional[downcast[P.Target, Movable & Deinitable]](None)
            _ = step.fit(X, rebind[Optional[P.Target]](none))
        else:
            var target = Optional[T](y.copy())
            _ = step.fit(X, rebind[Optional[P.Target]](target))
    else:
        comptime assert False, "pipeline transformer must support fit or fit_transform"


comptime _RoutesTrainingCopy[P: BaseEstimator] = (
    conforms_to(P, _TrainingCopyRouter)
    or (not conforms_to(P, FitTransformer) and (
        conforms_to(P, TransformCopyRequestProvider)
        or conforms_to(P, _ProjectionCopyRoutingPipeline)
        or conforms_to(P, MutableTransformCopyRequestProvider)
    ))
)


def _resolve_training_step_copy[Step: BaseEstimator](
    step: Step, metadata: Dict[String, Bool], mut accepted: Set[String],
    mut requests: List[Optional[Bool]],
) raises -> Bool:
    comptime if conforms_to(Step, _TrainingCopyRouter):
        return step._resolve_training_copy(metadata, accepted, requests)
    elif conforms_to(Step, TransformerMixin) and _RoutesTrainingCopy[Step]:
        return _resolve_projection_step(step, metadata, accepted, requests)
    else:
        return False


trait _FitCopyRoutingPipeline(SupervisedEstimator):
    def _resolve_fit_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool: ...

    def _fit_with_copy(
        mut self, X: Self.Input, y: Self.Target,
        requests: List[Optional[Bool]], mut index: Int,
    ) raises: ...


trait _GroupsRoutingPipeline(BaseEstimator):
    def _resolve_fit_groups[training: Bool, G: Copyable & Deinitable](
        self, metadata: Dict[String, G], mut accepted: Set[String],
    ) raises -> Bool: ...


trait _FitGroupsRoutingPipeline(_GroupsRoutingPipeline, SupervisedEstimator):
    def _fit_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Self.Target, metadata: Dict[String, G],
    ) raises: ...


trait _OptionalFitGroupsRoutingPipeline(_GroupsRoutingPipeline, UnsupervisedEstimator):
    def _fit_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, G],
    ) raises: ...


trait _FitGroupsWeightRoutingPipeline(_FitGroupsRoutingPipeline, _FitWeightRoutingPipeline):
    def _fit_with_groups_and_weights[G: Copyable & Deinitable, W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Self.Target,
        groups_metadata: Dict[String, G], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises: ...


trait _TrainingGroupsRoutingPipeline(_GroupsRoutingPipeline, FitTransformer):
    def _fit_transform_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, G],
    ) raises -> Self.Transformed: ...


trait _TrainingGroupsWeightRoutingPipeline(_TrainingGroupsRoutingPipeline, _FitWeightRoutingPipeline):
    def _fit_transform_with_groups_and_weights[
        T: Copyable & Deinitable, G: Copyable & Deinitable, W: Copyable & Deinitable,
    ](
        mut self, X: Self.Input, y: Optional[T],
        groups_metadata: Dict[String, G], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.Transformed: ...


trait _TrainingGroupsWeightRouter(_TrainingGroupsRoutingPipeline, FitTransformWeightRouter):
    def _fit_transform_with_routed_groups_and_weights[
        G: Copyable & Deinitable, W: Copyable & Deinitable,
    ](
        mut self, X: Self.Input, y: Optional[Self.Target],
        groups_metadata: Dict[String, G], metadata: Dict[String, W],
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.Transformed: ...


trait _LabeledTrainingGroupsRouter(_GroupsRoutingPipeline, LabeledTransformer):
    def _fit_transform_table_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, G],
    ) raises -> Self.LabeledOutput: ...


trait _OutputTrainingGroupsRouter(_GroupsRoutingPipeline, ConfigurableTransformOutput):
    def _fit_transform_output_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, G],
    ) raises -> Self.TransformOutput: ...


trait _LabeledTrainingGroupsWeightRouter(
    _LabeledTrainingGroupsRouter, _LabeledFitTransformWeightRoutingPipeline, _FitWeightRoutingPipeline
):
    def _fit_transform_table_with_groups_and_weights[
        G: Copyable & Deinitable, W: Copyable & Deinitable,
    ](
        mut self, X: Self.Input, y: Optional[Self.Target],
        groups_metadata: Dict[String, G], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.LabeledOutput: ...


trait _OutputTrainingGroupsWeightRouter(
    _OutputTrainingGroupsRouter, _OutputFitTransformWeightRoutingPipeline, _FitWeightRoutingPipeline
):
    def _fit_transform_output_with_groups_and_weights[
        G: Copyable & Deinitable, W: Copyable & Deinitable,
    ](
        mut self, X: Self.Input, y: Optional[Self.Target],
        groups_metadata: Dict[String, G], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.TransformOutput: ...


def _skip_grouped_copy(
    slots: List[Optional[Bool]], requests: List[Optional[Bool]], mut index: Int,
) raises:
    # A groups-only provider has no joint copy entry point.
    for _ in slots:
        if requests[index]:
            raise Error("TypeError: pipeline step cannot combine groups with copy")
        index += 1


def _validate_pipeline_groups[
    P: _GroupsRoutingPipeline, G: Copyable & Deinitable, //, training: Bool,
](
    pipeline: P, metadata: Dict[String, G], method: String,
) raises:
    var accepted = Set[String]()
    var unset = pipeline._resolve_fit_groups[training](metadata, accepted)
    if len(accepted) != len(metadata):
        raise Error(t"TypeError: Pipeline.{method} got unexpected metadata keys")
    if unset:
        raise Error("UnsetMetadataPassedError: groups was not requested")


comptime _RoutesDirectPrefixGroups[P: TransformerMixin, E: SupervisedEstimator] = (
    downcast[P, FitTransformGroupsRequestProvider].Target == E.Target
    if conforms_to(P, FitTransformGroupsRequestProvider) else False
)


comptime _RoutesPrefixGroups[P: TransformerMixin, E: SupervisedEstimator] = (
    _RoutesDirectPrefixGroups[P, E]
    or (downcast[P, _TrainingGroupsRoutingPipeline].Target == E.Target
        if conforms_to(P, _TrainingGroupsRoutingPipeline) else False)
)


comptime _RoutesFitGroups[P: TransformerMixin, E: SupervisedEstimator] = (
    _RoutesPrefixGroups[P, E]
    or conforms_to(E, _FitGroupsRoutingPipeline)
    or conforms_to(E, FitGroupsRequestProvider)
) and conforms_to(E.Target, Copyable & Deinitable) and conforms_to(P.Transformed, Deinitable)


def _resolve_group_request[G: Copyable & Deinitable](
    request: GroupsRequest, metadata: Dict[String, G], mut accepted: Set[String],
) -> Bool:
    var key = request.requested_name()
    if key:
        if key.value() in metadata:
            accepted.add(key.value())
    elif request.value().isa[NoneType]() and "groups" in metadata:
        accepted.add("groups")
        return True
    return False


def _validate_pipeline_names(first: String, last: String) raises:
    validate_names([first, last], ["steps", "memory", "verbose", "transform_input"])


def _pipeline_input_features[P: TransformerMixin](first: P, name: String) raises -> Int:
    comptime if conforms_to(P, UnionInputFeatures):
        return first.n_features_in_()
    elif conforms_to(P, InputFeatureCount):
        return first.get_n_features_in()
    else:
        raise Error("AttributeError: first pipeline step " + name +
                    " does not expose n_features_in_")


def _pipeline_feature_names[P: TransformerMixin, E: BaseEstimator](
    first: P, last: E, first_name: String, last_name: String,
    input_features: Optional[List[String]],
) raises -> List[String]:
    comptime if conforms_to(P, _PassthroughStep):
        comptime if conforms_to(E, UnionFeatureNames):
            return last.get_feature_names_out(input_features)
        else:
            raise Error("AttributeError: Estimator " + last_name + " does not provide get_feature_names_out")
    elif conforms_to(P, UnionFeatureNames):
        var names = first.get_feature_names_out(input_features)
        comptime if conforms_to(E, UnionFeatureNames):
            return last.get_feature_names_out(Optional[List[String]](names^))
        else:
            raise Error("AttributeError: Estimator " + last_name + " does not provide get_feature_names_out")
    else:
        raise Error("AttributeError: Estimator " + first_name + " does not provide get_feature_names_out")


trait _TrainingProjectionCopyRouter(BaseEstimator):
    def _resolve_training_projection_copy[labeled: Bool](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool: ...


trait _LabeledTrainingCopyRouter(LabeledTransformer, _TrainingProjectionCopyRouter):
    def _fit_transform_table_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.LabeledOutput: ...


trait _OutputTrainingCopyRouter(ConfigurableTransformOutput, _TrainingProjectionCopyRouter):
    def _fit_transform_output_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.TransformOutput: ...


trait _TrainingProjectionCopyWeightRouter(FitTransformProjectionWeightRouter):
    def _fit_transform_table_with_copy_and_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.LabeledOutput: ...

    def _fit_transform_output_with_copy_and_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.TransformOutput: ...


comptime _RoutesLabeledTrainingCopy[P: BaseEstimator, E: BaseEstimator] = (
    conforms_to(E, LabeledTransformer)
    and (_RoutesTrainingCopy[P] or conforms_to(E, _LabeledTrainingCopyRouter))
)
comptime _RoutesOutputTrainingCopy[P: BaseEstimator, E: BaseEstimator] = (
    conforms_to(E, ConfigurableTransformOutput)
    and (_RoutesTrainingCopy[P] or conforms_to(E, _OutputTrainingCopyRouter))
)


def _resolve_terminal_training_projection_copy[labeled: Bool, E: BaseEstimator](
    step: E, metadata: Dict[String, Bool], mut accepted: Set[String],
    mut requests: List[Optional[Bool]],
) raises -> Bool:
    comptime if conforms_to(E, _TrainingProjectionCopyRouter):
        comptime if (labeled and conforms_to(E, _LabeledTrainingCopyRouter)) or (
            not labeled and conforms_to(E, _OutputTrainingCopyRouter)
        ):
            return step._resolve_training_projection_copy[labeled](metadata, accepted, requests)
    return False


def _training_projection_copy_requests[labeled: Bool, E: _TrainingProjectionCopyRouter](
    step: E, metadata: Dict[String, Bool], method: String,
) raises -> List[Optional[Bool]]:
    var accepted = Set[String]()
    var requests = List[Optional[Bool]]()
    var unset = step._resolve_training_projection_copy[labeled](metadata, accepted, requests)
    _validate_copy_metadata(method, len(metadata), len(accepted), unset)
    return requests^


trait _FitWeightRoutingPipeline(SupervisedEstimator):
    comptime FitMetadataWeight: AnyType

    def _append_fit_weight_requests(self, mut requests: List[SampleWeightRequest]):
        ...

    def _resolve_fit_weights[W: Copyable & Deinitable](
        self, metadata: Dict[String, W], mut used: Set[String],
        mut keys: List[Optional[String]],
    ) raises -> Bool:
        ...

    def _fit_with_routed_training_metadata[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Self.Target, metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises: ...


trait _FitTransformWeightRoutingPipeline(FitTransformer):
    def _fit_transform_with_training_metadata[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.Transformed:
        ...


trait _LabeledFitTransformWeightRoutingPipeline(LabeledTransformer):
    def _fit_transform_table_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.LabeledOutput:
        ...


trait _OutputFitTransformWeightRoutingPipeline(ConfigurableTransformOutput):
    def _fit_transform_output_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.TransformOutput:
        ...


trait _NamedWeightedPipeline(WeightedSupervisedEstimator):
    def _fit_weight_key(self) -> String:
        ...


trait _ScoreRoutingPipeline(SupervisedScorer):
    def _score_weight_request(self) -> SampleWeightRequest:
        ...


def _resolve_score_weight[W: Copyable & Deinitable](
    request: SampleWeightRequest, metadata: Dict[String, W],
) raises -> Optional[W]:
    if len(metadata) == 0:
        return None
    if len(metadata) == 1:
        var weights = request.route(metadata)
        if weights:
            return weights^
    raise Error("TypeError: Pipeline.score got unexpected metadata keys")


def _resolve_prediction_copy[P: TransformerMixin, E: Predictor, //, mutable_input: Bool](
    prefix: P, final: E, metadata: Dict[String, Bool], mut accepted: Set[String],
    mut requests: List[Optional[Bool]],
) raises -> Bool:
    var unset = _resolve_projection_step[mutable_input](prefix, metadata, accepted, requests)
    comptime if conforms_to(E, _PredictCopyRoutingPipeline):
        var final_unset = final._resolve_predict_copy[True](metadata, accepted, requests)
        return unset or final_unset
    elif conforms_to(E, PredictCopyRequestProvider):
        var final_unset = _resolve_copy_request(
            final.get_predict_request(), metadata, accepted, requests,
        )
        return unset or final_unset
    return unset


def _predict_final_with_copy[E: Predictor](
    final: E, mut X: E.Input, requests: List[Optional[Bool]], step: Int,
) raises -> E.Prediction:
    comptime if conforms_to(E, _PredictCopyRoutingPipeline):
        return final._predict_mutable_with_copy(X, requests, step)
    elif conforms_to(E, PredictCopyRequestProvider):
        var copy = requests[step]
        if copy:
            return final.predict(X, copy=copy)
    return final.predict(X)


trait _ScoreCopyRoutingPipeline(SupervisedScorer):
    def score(
        self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
        *, copy_metadata: Dict[String, Bool],
    ) raises -> Float64:
        ...

    def _resolve_score_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        ...

    def _score_with_copy(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
        requests: List[Optional[Bool]], step: Int,
    ) raises -> Float64:
        ...

    def _score_mutable_with_copy(
        self, mut X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
        requests: List[Optional[Bool]], step: Int,
    ) raises -> Float64:
        ...


trait _OptionalScoreCopyRoutingPipeline(UnsupervisedScorer):
    comptime ScoreWeight: Movable

    def _score_with_copy(
        self, X: Self.Input, y: Optional[Self.Target],
        sample_weight: Optional[Self.ScoreWeight], copy_metadata: Dict[String, Bool],
    ) raises -> Float64:
        ...

    def _resolve_score_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        ...

    def _score_mutable_with_copy(
        self, mut X: Self.Input, y: Optional[Self.Target],
        sample_weight: Optional[Self.ScoreWeight],
        requests: List[Optional[Bool]], index: Int,
    ) raises -> Float64:
        ...


def _project_mutable_step_with_copy[Step: TransformerMixin](
    step: Step, mut X: Step.Input, requests: List[Optional[Bool]], mut index: Int,
) raises -> Step.Transformed:
    comptime if conforms_to(Step, _ProjectionCopyRoutingPipeline):
        check_is_fitted(step)
        return step._project_mutable_with_copy(X, requests, index)
    elif conforms_to(Step, TransformCopyRequestProvider):
        return _project_step_with_copy(step, X, requests, index)
    elif conforms_to(Step, MutableTransformCopyRequestProvider):
        var copy = requests[index]
        index += 1
        if copy:
            return step.transform(X, copy=copy)
        return step.transform(X)
    else:
        return step.transform(X)


comptime _RoutesPrefixFitWeight[P: TransformerMixin] = (
    conforms_to(P, FitTransformWeightRouter)
    or (conforms_to(P, FitMetadataRequestProvider) and (
        conforms_to(P, WeightedFitTransformer) or conforms_to(P, WeightedUnsupervisedEstimator)
    ))
)
comptime _RoutesFinalFitWeight[E: SupervisedEstimator] = (
    conforms_to(E, WeightedSupervisedEstimator) and (
        conforms_to(E, FitScoreMetadataRequestProvider)
        or conforms_to(E, FitMetadataRequestProvider)
    )
)
comptime _RoutesFitWeights[P: TransformerMixin, E: SupervisedEstimator] = (
    _RoutesPrefixFitWeight[P] or _RoutesFinalFitWeight[E]
    or conforms_to(E, _FitWeightRoutingPipeline) or conforms_to(E, FitWeightRouter)
)
comptime _RoutesFitTransformWeights[P: TransformerMixin, E: SupervisedEstimator] = (
    conforms_to(E, _FitTransformWeightRoutingPipeline)
    or (_RoutesPrefixFitWeight[P]
        and not conforms_to(E, WeightedSupervisedEstimator)
        and not conforms_to(E, _FitWeightRoutingPipeline))
    or (conforms_to(E, TransformerMixin) and _RoutesFinalFitWeight[E])
)
comptime _RoutesLabeledFitTransformWeights[P: TransformerMixin, E: SupervisedEstimator] = (
    conforms_to(E, LabeledTransformer) and (
        conforms_to(E, _LabeledFitTransformWeightRoutingPipeline)
        or (_RoutesPrefixFitWeight[P]
            and not conforms_to(E, WeightedSupervisedEstimator)
            and not conforms_to(E, _FitWeightRoutingPipeline))
        or _RoutesFinalFitWeight[E]
    )
)
comptime _RoutesOutputFitTransformWeights[P: TransformerMixin, E: SupervisedEstimator] = (
    conforms_to(E, ConfigurableTransformOutput) and (
        conforms_to(E, _OutputFitTransformWeightRoutingPipeline)
        or (_RoutesPrefixFitWeight[P]
            and not conforms_to(E, WeightedSupervisedEstimator)
            and not conforms_to(E, _FitWeightRoutingPipeline))
        or _RoutesFinalFitWeight[E]
    )
)
comptime _SupportsCombinedPrefix[P: TransformerMixin, E: SupervisedEstimator] = (
    not (_RoutesPrefixGroups[P, E] and _RoutesPrefixFitWeight[P])
    or conforms_to(P, _TrainingGroupsWeightRoutingPipeline)
    or conforms_to(P, _TrainingGroupsWeightRouter)
)
comptime _SupportsCombinedFinalFit[E: SupervisedEstimator] = (
    conforms_to(E, _FitGroupsWeightRoutingPipeline)
    or conforms_to(E, FitGroupsWeightRouter)
    or not (
        (conforms_to(E, _FitGroupsRoutingPipeline) or conforms_to(E, FitGroupsRequestProvider))
        and (conforms_to(E, _FitWeightRoutingPipeline) or conforms_to(E, FitWeightRouter)
             or _RoutesFinalFitWeight[E])
    )
)
comptime _PrefixFitWeight[P: TransformerMixin] = (
    P.FitMetadataWeight if conforms_to(P, FitTransformWeightRouter) else (
        P.FitTransformWeight if conforms_to(P, WeightedFitTransformer) else (
            P.FitWeight if conforms_to(P, WeightedUnsupervisedEstimator) else Int
        )
    )
)
comptime _TerminalSampleWeight[E: SupervisedEstimator] = (
    E.SampleWeight if conforms_to(E, WeightedSupervisedEstimator) else (
        E.SampleWeight if conforms_to(E, SupervisedScorer) else Int
    )
)
comptime _PipelineFitMetadataWeight[P: TransformerMixin, E: SupervisedEstimator] = (
    _PrefixFitWeight[P] if _RoutesPrefixFitWeight[P] else (
        E.FitMetadataWeight if conforms_to(E, _FitWeightRoutingPipeline) else (
            E.FitMetadataWeight if conforms_to(E, FitWeightRouter) else _TerminalSampleWeight[E]
        )
    )
)


comptime _RoutesPrefixProjectionCopy[P: TransformerMixin] = (
    conforms_to(P, TransformCopyRequestProvider)
    or conforms_to(P, _ProjectionCopyRoutingPipeline)
    or conforms_to(P, MutableTransformCopyRequestProvider)
)
comptime _RoutesOutputProjectionCopy[P: TransformerMixin, E: BaseEstimator] = (
    conforms_to(E, TransformOutputProvider) and (
        _RoutesPrefixProjectionCopy[P]
        or conforms_to(E, _OutputProjectionCopyRoutingPipeline)
        or conforms_to(E, TransformOutputCopyRequest)
        or conforms_to(E, MutableTransformOutputCopyRequest)
    )
)
comptime _RoutesTableProjectionCopy[P: TransformerMixin, E: BaseEstimator] = (
    conforms_to(E, LabeledTransform) and (
        _RoutesPrefixProjectionCopy[P]
        or conforms_to(E, _LabeledProjectionCopyRoutingPipeline)
        or conforms_to(E, TransformTableCopyRequest)
        or conforms_to(E, MutableTransformTableCopyRequest)
    )
)


def _resolve_output_projection_step[E: TransformOutputProvider](
    step: E, metadata: Dict[String, Bool], mut accepted: Set[String],
    mut requests: List[Optional[Bool]],
) raises -> Bool:
    comptime if conforms_to(E, _OutputProjectionCopyRoutingPipeline):
        return step._resolve_output_projection_copy[True](metadata, accepted, requests)
    elif conforms_to(E, TransformOutputCopyRequest):
        return _resolve_copy_request(step.get_transform_request(), metadata, accepted, requests)
    elif conforms_to(E, MutableTransformOutputCopyRequest):
        return _resolve_copy_request(step.get_transform_request(), metadata, accepted, requests)
    else:
        return False


def _project_output_step_with_copy[E: TransformOutputProvider](
    step: E, mut X: E.Input, requests: List[Optional[Bool]], mut index: Int,
) raises -> E.TransformOutput:
    comptime if conforms_to(E, _OutputProjectionCopyRoutingPipeline):
        check_is_fitted(step)
        return step._project_output_mutable_with_copy(X, requests, index)
    elif conforms_to(E, TransformOutputCopyRequest):
        var copy = requests[index]
        index += 1
        if copy:
            return step.transform_output(X, copy=copy)
    elif conforms_to(E, MutableTransformOutputCopyRequest):
        var copy = requests[index]
        index += 1
        if copy:
            return step.transform_output(X, copy=copy)
    return step.transform_output(X)


def _resolve_labeled_projection_step[E: LabeledTransform](
    step: E, metadata: Dict[String, Bool], mut accepted: Set[String],
    mut requests: List[Optional[Bool]],
) raises -> Bool:
    comptime if conforms_to(E, _LabeledProjectionCopyRoutingPipeline):
        return step._resolve_labeled_projection_copy[True](metadata, accepted, requests)
    elif conforms_to(E, TransformTableCopyRequest):
        return _resolve_copy_request(step.get_transform_request(), metadata, accepted, requests)
    elif conforms_to(E, MutableTransformTableCopyRequest):
        return _resolve_copy_request(step.get_transform_request(), metadata, accepted, requests)
    else:
        return False


def _project_table_step_with_copy[E: LabeledTransform](
    step: E, mut X: E.Input, requests: List[Optional[Bool]], mut index: Int,
) raises -> E.LabeledOutput:
    comptime if conforms_to(E, _LabeledProjectionCopyRoutingPipeline):
        check_is_fitted(step)
        return step._project_mutable_table_with_copy(X, requests, index)
    elif conforms_to(E, TransformTableCopyRequest):
        var copy = requests[index]
        index += 1
        if copy:
            return step.transform_table(X, copy=copy)
    elif conforms_to(E, MutableTransformTableCopyRequest):
        var copy = requests[index]
        index += 1
        if copy:
            return step.transform_table(X, copy=copy)
    return step.transform_table(X)


trait _PipelineOutputConfiguration(BaseEstimator):
    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        ...


comptime _SupportsOutputConfiguration[Step: BaseEstimator] = (
    conforms_to(Step, ConfigurableTransformOutput)
    or conforms_to(Step, _PipelineOutputConfiguration)
)


def _set_step_output[Step: BaseEstimator](mut step: Step, transform: Optional[String]) raises:
    comptime if conforms_to(Step, ConfigurableTransformOutput):
        _ = step.set_output(transform=transform)
    elif conforms_to(Step, _PipelineOutputConfiguration):
        _ = step.set_output(transform=transform)


struct Pipeline[
    P: TransformerMixin & Deinitable,
    E: SupervisedEstimator & Predictor & Deinitable,
](SupervisedEstimator, PredictivePipeline, SliceablePipeline, _ConfigurablePipelineSteps,
  UnionFeatureNames, UnionInputFeatures, InputFeatureCount,
  Copyable where conforms_to(P, Copyable) and conforms_to(E, Copyable),
  TransformEstimator where conforms_to(E, TransformerMixin) or conforms_to(E, FitTransformer),
  TransformerMixin where conforms_to(E, TransformerMixin),
  TransformingPipeline where conforms_to(E, TransformerMixin),
  _ProjectionCopyPipeline where conforms_to(E, TransformerMixin) and (
      conforms_to(P, TransformCopyRequestProvider) or conforms_to(P, _ProjectionCopyRoutingPipeline)
      or conforms_to(E, TransformCopyRequestProvider) or conforms_to(E, _ProjectionCopyRoutingPipeline)
      or conforms_to(P, MutableTransformCopyRequestProvider) or conforms_to(E, MutableTransformCopyRequestProvider)
  ),
  FitTransformer where conforms_to(E, FitTransformer) or conforms_to(E, TransformerMixin),
  FitTransformGroupsRequestProvider where (conforms_to(E, FitTransformer) or conforms_to(E, TransformerMixin))
      and conforms_to(P, FitTransformGroupsRequestProvider)
      and _RoutesDirectPrefixGroups[P, E]
      and conforms_to(E.Target, Copyable & Deinitable)
      and conforms_to(P.Transformed, Deinitable),
  _GroupsRoutingPipeline where _RoutesFitGroups[P, E],
  _FitGroupsRoutingPipeline where _RoutesFitGroups[P, E],
  _FitGroupsWeightRoutingPipeline where _RoutesFitGroups[P, E] and _RoutesFitWeights[P, E]
      and _SupportsCombinedPrefix[P, E] and _SupportsCombinedFinalFit[E],
  _TrainingGroupsRoutingPipeline where _RoutesFitGroups[P, E]
      and (conforms_to(E, FitTransformer) or conforms_to(E, TransformerMixin)),
  _TrainingGroupsWeightRoutingPipeline where _RoutesFitGroups[P, E] and _RoutesFitWeights[P, E]
      and _RoutesFitTransformWeights[P, E] and _SupportsCombinedPrefix[P, E]
      and (conforms_to(E, FitTransformer) or conforms_to(E, TransformerMixin))
      and (not conforms_to(E, _TrainingGroupsRoutingPipeline & _FitTransformWeightRoutingPipeline)
          or conforms_to(E, _TrainingGroupsWeightRoutingPipeline)),
  _LabeledTrainingGroupsRouter where _RoutesFitGroups[P, E]
      and conforms_to(E, LabeledTransformer),
  _LabeledTrainingGroupsWeightRouter where _RoutesFitGroups[P, E] and _RoutesFitWeights[P, E]
      and _SupportsCombinedPrefix[P, E] and _RoutesLabeledFitTransformWeights[P, E]
      and (not conforms_to(E, _LabeledTrainingGroupsRouter & _LabeledFitTransformWeightRoutingPipeline)
          or conforms_to(E, _LabeledTrainingGroupsWeightRouter)),
  _OutputTrainingGroupsRouter where _RoutesFitGroups[P, E]
      and conforms_to(E, ConfigurableTransformOutput),
  _OutputTrainingGroupsWeightRouter where _RoutesFitGroups[P, E] and _RoutesFitWeights[P, E]
      and _SupportsCombinedPrefix[P, E] and _RoutesOutputFitTransformWeights[P, E]
      and (not conforms_to(E, _OutputTrainingGroupsRouter & _OutputFitTransformWeightRoutingPipeline)
          or conforms_to(E, _OutputTrainingGroupsWeightRouter)),
  LabeledTransform where conforms_to(E, LabeledTransform),
  LabeledTransformer where conforms_to(E, LabeledTransformer),
  TransformOutputProvider where conforms_to(E, TransformOutputProvider),
  ConfigurableTransformOutput where conforms_to(E, ConfigurableTransformOutput),
  _PipelineOutputConfiguration where _SupportsOutputConfiguration[P] or _SupportsOutputConfiguration[E],
  _OutputProjectionCopyPipeline where _RoutesOutputProjectionCopy[P, E],
  _LabeledProjectionCopyPipeline where _RoutesTableProjectionCopy[P, E],
  SampleWeightEstimator where conforms_to(E, SampleWeightEstimator),
  SupervisedScorer where conforms_to(E, SupervisedScorer),
  _PredictCopyRoutingPipeline where conforms_to(P, TransformCopyRequestProvider)
      or conforms_to(P, _ProjectionCopyRoutingPipeline)
      or conforms_to(P, MutableTransformCopyRequestProvider)
      or conforms_to(E, PredictCopyRequestProvider)
      or conforms_to(E, _PredictCopyRoutingPipeline),
  _ScoreRoutingPipeline where conforms_to(E, SupervisedScorer) and (
      conforms_to(E, FitScoreMetadataRequestProvider) or conforms_to(E, _ScoreRoutingPipeline)
  ),
  _ScoreCopyRoutingPipeline where conforms_to(E, SupervisedScorer) and (
      conforms_to(P, TransformCopyRequestProvider)
      or conforms_to(P, _ProjectionCopyRoutingPipeline)
      or conforms_to(P, MutableTransformCopyRequestProvider)
      or conforms_to(E, _ScoreCopyRoutingPipeline)
  ),
  ClassifierMixin where conforms_to(E, ClassifierMixin),
  RegressorMixin where conforms_to(E, RegressorMixin),
  ClassifierClasses where conforms_to(E, ClassifierClasses),
  NumericClassifierClasses where conforms_to(E, NumericClassifierClasses),
  _NamedWeightedPipeline where conforms_to(E, WeightedSupervisedEstimator),
  _FitCopyRoutingPipeline where _RoutesTrainingCopy[P] or conforms_to(E, _FitCopyRoutingPipeline),
  _TrainingCopyRouter where (conforms_to(E, FitTransformer) or conforms_to(E, TransformerMixin))
      and (_RoutesTrainingCopy[P] or _RoutesTrainingCopy[E]),
  _TrainingProjectionCopyRouter where _RoutesLabeledTrainingCopy[P, E] or _RoutesOutputTrainingCopy[P, E],
  _LabeledTrainingCopyRouter where _RoutesLabeledTrainingCopy[P, E]
        and (_RoutesLabeledTrainingCopy[P, E] or _RoutesOutputTrainingCopy[P, E]),
  _OutputTrainingCopyRouter where _RoutesOutputTrainingCopy[P, E]
        and (_RoutesLabeledTrainingCopy[P, E] or _RoutesOutputTrainingCopy[P, E]),
  _FitWeightRoutingPipeline where _RoutesFitWeights[P, E],
  FitWeightRouter where _RoutesFitWeights[P, E] and conforms_to(
      _PipelineFitMetadataWeight[P, E], Copyable & Deinitable
  ),
  _FitTransformWeightRoutingPipeline where _RoutesFitTransformWeights[P, E]
      and (conforms_to(E, FitTransformer) or conforms_to(E, TransformerMixin)),
  FitTransformWeightRouter where _RoutesFitTransformWeights[P, E] and _RoutesFitWeights[P, E]
      and (conforms_to(E, FitTransformer) or conforms_to(E, TransformerMixin)),
  _TrainingCopyWeightRouter where _RoutesFitTransformWeights[P, E] and _RoutesFitWeights[P, E]
      and (conforms_to(E, FitTransformer) or conforms_to(E, TransformerMixin))
      and (_RoutesTrainingCopy[P] or _RoutesTrainingCopy[E]),
  _LabeledFitTransformWeightRoutingPipeline where _RoutesLabeledFitTransformWeights[P, E],
  _OutputFitTransformWeightRoutingPipeline where _RoutesOutputFitTransformWeights[P, E],
  ProbabilityPredictor where conforms_to(E, ProbabilityPredictor),
  ProbabilityAvailability where conforms_to(E, ProbabilityAvailability),
  LogProbabilityPredictor where conforms_to(E, LogProbabilityPredictor),
  DecisionFunction where conforms_to(E, DecisionFunction),
  _InferenceCopyRoutingPipeline where conforms_to(P, TransformCopyRequestProvider)
      or conforms_to(P, _ProjectionCopyRoutingPipeline)
      or conforms_to(P, MutableTransformCopyRequestProvider)
      or conforms_to(E, _InferenceCopyRoutingPipeline),
  _ProbabilityCopyRoutingPipeline where conforms_to(E, ProbabilityPredictor) and (
      conforms_to(P, TransformCopyRequestProvider)
      or conforms_to(P, _ProjectionCopyRoutingPipeline)
      or conforms_to(P, MutableTransformCopyRequestProvider)
      or conforms_to(E, _ProbabilityCopyRoutingPipeline)
  ),
  _LogProbabilityCopyRoutingPipeline where conforms_to(E, LogProbabilityPredictor) and (
      conforms_to(P, TransformCopyRequestProvider)
      or conforms_to(P, _ProjectionCopyRoutingPipeline)
      or conforms_to(P, MutableTransformCopyRequestProvider)
      or conforms_to(E, _LogProbabilityCopyRoutingPipeline)
  ),
  _DecisionCopyRoutingPipeline where conforms_to(E, DecisionFunction) and (
      conforms_to(P, TransformCopyRequestProvider)
      or conforms_to(P, _ProjectionCopyRoutingPipeline)
      or conforms_to(P, MutableTransformCopyRequestProvider)
      or conforms_to(E, _DecisionCopyRoutingPipeline)
  ),
  SampleScorer where conforms_to(E, SampleScorer),
):
    """A named transformer followed by a supervised predictor.

    Components are move-owned and used directly (memory=None semantics).
    Feature names are delegated through both steps when supported.
    Scoring is conditional on the final estimator's SupervisedScorer capability.
    Probability and decision methods follow the final estimator's capabilities.
    Training and inference transformations follow separate final-step capabilities.
    """
    comptime Prefix = Self.P
    comptime Final = Self.E
    comptime Input = Self.P.Input
    comptime Target = Self.E.Target
    comptime Prediction = Self.E.Prediction
    comptime ClassLabelDType where conforms_to(
        Self.E, NumericClassifierClasses
    ) = Self.E.ClassLabelDType
    comptime Transformed where conforms_to(Self.E, FitTransformer) or conforms_to(
        Self.E, TransformerMixin
    ) = Self.E.Transformed if conforms_to(Self.E, TransformerMixin) else (
        Self.E.Transformed if conforms_to(Self.E, FitTransformer) else NoneType
    )
    comptime LabeledOutput where conforms_to(Self.E, LabeledTransform) = Self.E.LabeledOutput
    comptime TransformOutput where conforms_to(
        Self.E, TransformOutputProvider
    ) = Self.E.TransformOutput
    comptime PrefixWeight = _PrefixFitWeight[Self.P]
    comptime SampleWeight = _TerminalSampleWeight[Self.E]
    comptime RoutesPrefixFitWeight = _RoutesPrefixFitWeight[Self.P]
    comptime RoutesFinalFitWeight = _RoutesFinalFitWeight[Self.E]
    comptime FitMetadataWeight = downcast[
        _PipelineFitMetadataWeight[Self.P, Self.E], Copyable & Deinitable
    ]
    comptime FitTransformGroups where conforms_to(
        Self.P, FitTransformGroupsRequestProvider
    ) = Self.P.FitTransformGroups
    comptime Probabilities = Self.E.Probabilities if conforms_to(Self.E, ProbabilityPredictor) else Int
    comptime Decision = Self.E.Decision if conforms_to(Self.E, DecisionFunction) else Int
    comptime SampleScores = Self.E.SampleScores if conforms_to(Self.E, SampleScorer) else Int
    comptime Params = PipelineParams[Self.P.Params, Self.E.Params]
    var transformer_name: String
    var estimator_name: String
    var transformer: Self.P
    var estimator: Self.E

    def _step_name(self, index: Int) -> String:
        return self.transformer_name if index == 0 else self.estimator_name

    # Each stored step lives for the supplied immutable borrow of the pipeline.
    def _prefix_step[origin: ImmOrigin](
        ref[origin] self,
    ) -> ref[origin] Self.Prefix:
        return Pointer(to=self.transformer).unsafe_origin_cast[origin]()[]

    def _final_step[origin: ImmOrigin](
        ref[origin] self,
    ) -> ref[origin] Self.Final:
        return Pointer(to=self.estimator).unsafe_origin_cast[origin]()[]

    def flat_steps[origin: ImmOrigin](
        ref[origin] self,
    ) -> FlatPipelineSteps[Self.P, Self.E, origin] where conforms_to(Self.E, PipelineSteps):
        """Borrow the prefix and the two immediate steps of a sequential tail."""
        return FlatPipelineSteps[Self.P, Self.E, origin](
            Pointer(to=self._prefix_step()), Pointer(to=self._final_step()),
            Pointer(to=self.transformer_name).unsafe_origin_cast[origin](),
        )

    def _set_named_step_params[Step: BaseEstimator](
        mut self, name: StringSpan, params: Step.Params,
    ) raises:
        var index = self._step_index(name)
        _set_named_step_params[Step](self.transformer, self.estimator, index, name, params)

    def get_flat_step_params[Step: BaseEstimator](
        self, name: StringSpan, deep: Bool = True,
    ) raises -> Step.Params where conforms_to(Self.E, PipelineSteps):
        """Return the named step's owned parameter record."""
        return self.flat_steps().named_step[Step](name).get_params(deep)

    def set_flat_step_params[origin: MutOrigin, //, Step: BaseEstimator](
        ref[origin] self, name: StringSpan, params: Step.Params,
    ) raises -> ref[self] Self where conforms_to(Self.E, _ConfigurablePipelineSteps):
        """Set one named step's configuration and return the pipeline."""
        _set_flat_step_params[Step](
            self.transformer, self.estimator, self.transformer_name, name, params,
        )
        return self

    def flat_slice[origin: ImmOrigin, //, start: Int = 0, stop: Int = 3, stride: Int = 1](
        ref[origin] self,
    ) -> FlatPipelineSlice[Self, Self.P, Self.E, origin, start, stop, stride] where conforms_to(Self.E, PipelineSteps):
        """Borrow a half-open range across the prefix and the two steps of its tail."""
        return FlatPipelineSlice[Self, Self.P, Self.E, origin, start, stop, stride](Pointer(to=self))

    def __init__(
        out self, var transformer: Self.P, var estimator: Self.E,
        *, transformer_name: String = "transformer", estimator_name: String = "estimator",
    ) raises:
        comptime assert Self.P.Transformed == Self.E.Input, "pipeline intermediate types must match"
        self.transformer_name = transformer_name
        self.estimator_name = estimator_name
        self.transformer = transformer^
        self.estimator = estimator^
        self._validate_names()

    def _validate_names(self) raises:
        _validate_pipeline_names(self.transformer_name, self.estimator_name)

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.transformer_name, self.estimator_name,
                           self.transformer.get_params(deep), self.estimator.get_params(deep))

    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _validate_pipeline_names(params.transformer_name, params.estimator_name)
        self.transformer_name = params.transformer_name
        self.estimator_name = params.estimator_name
        _ = self.transformer.set_params(params.transformer)
        _ = self.estimator.set_params(params.estimator)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(clone(self.transformer), clone(self.estimator),
                    transformer_name=self.transformer_name, estimator_name=self.estimator_name)

    def __sklearn_is_fitted__(self) -> Bool:
        return self.estimator.__sklearn_is_fitted__()

    def classes_(self) raises -> Self.Target where conforms_to(
        Self.E, ClassifierClasses
    ):
        """Return the final classifier's fitted classes in probability-column order."""
        return self.estimator.get_classes()

    def get_classes(self) raises -> Self.Target where conforms_to(
        Self.E, ClassifierClasses
    ):
        return self.classes_()

    def n_features_in_(self) raises -> Int:
        """Delegate to the first step without duplicating its learned state."""
        return _pipeline_input_features(self.transformer, self.transformer_name)

    def get_n_features_in(self) raises -> Int:
        return self.n_features_in_()

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None,
    ) raises -> List[String]:
        """Pass names through every step; children own validation and fit checks."""
        return _pipeline_feature_names(
            self.transformer, self.estimator, self.transformer_name, self.estimator_name, input_features,
        )

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._validate_names()
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _fit_transform(self.transformer, X, y)
            _ = self.estimator.fit(rebind[Self.E.Input](transformed), y)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"
        return self

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedSupervisedEstimator):
        """Fit the prefix normally and forward weights to the final estimator."""
        self._validate_names()
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _fit_transform(self.transformer, X, y)
            _ = self.estimator.fit(
                rebind[Self.E.Input](transformed), y,
                sample_weight=rebind[Self.E.SampleWeight](sample_weight),
            )
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, G: Copyable & Deinitable,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        groups_metadata: Dict[String, G],
    ) raises -> ref[self] Self where conforms_to(Self, _FitGroupsRoutingPipeline):
        """Route row groups to the training transforms used by fit."""
        _validate_pipeline_groups[False](self, groups_metadata, "fit")
        self._fit_with_groups(X, y, groups_metadata)
        return self

    def _resolve_fit_groups[training: Bool, G: Copyable & Deinitable](
        self, metadata: Dict[String, G], mut accepted: Set[String],
    ) raises -> Bool where conforms_to(Self, _GroupsRoutingPipeline):
        self._validate_names()
        var unset = False
        comptime if _RoutesPrefixGroups[Self.P, Self.E]:
            comptime if conforms_to(Self.P, _TrainingGroupsRoutingPipeline):
                unset = self.transformer._resolve_fit_groups[True](metadata, accepted)
            elif conforms_to(Self.P, FitTransformGroupsRequestProvider):
                comptime assert Self.P.FitTransformGroups == G, "pipeline group metadata types must match"
                unset = _resolve_group_request(
                    self.transformer.get_fit_transform_groups_request(), metadata, accepted,
                )
        comptime if conforms_to(Self.E, _FitGroupsRoutingPipeline):
            var final_unset = self.estimator._resolve_fit_groups[training](metadata, accepted)
            return unset or final_unset
        elif not training and conforms_to(Self.E, FitGroupsRequestProvider):
            comptime assert Self.E.FitGroups == G, "pipeline group metadata types must match"
            var final_unset = _resolve_group_request(
                self.estimator.get_fit_groups_request(), metadata, accepted,
            )
            return unset or final_unset
        return unset

    def _fit_prefix_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Self.Target, metadata: Dict[String, G],
    ) raises -> Self.P.Transformed where conforms_to(Self.Target, Copyable & Deinitable):
        comptime if _RoutesPrefixGroups[Self.P, Self.E]:
            comptime if conforms_to(Self.P, _TrainingGroupsRoutingPipeline):
                return self.transformer._fit_transform_with_groups(
                    X, rebind[Optional[Self.P.Target]](Optional[Self.Target](y.copy())), metadata,
                )
            elif conforms_to(Self.P, FitTransformGroupsRequestProvider):
                var groups = self.transformer.get_fit_transform_groups_request().route(metadata)
                if groups:
                    return self.transformer.fit_transform(
                        X, rebind[Optional[Self.P.Target]](Optional[Self.Target](y.copy())),
                        groups=rebind[Self.P.FitTransformGroups](groups.value()),
                    )
        return _fit_transform(self.transformer, X, y)

    def _fit_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Self.Target, metadata: Dict[String, G],
    ) raises where conforms_to(Self, _FitGroupsRoutingPipeline):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self._fit_prefix_with_groups(X, y, metadata)
            self._fit_terminal_with_groups(rebind[Self.E.Input](transformed), y, metadata)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _fit_terminal_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.E.Input, y: Self.Target, metadata: Dict[String, G],
    ) raises:
        comptime if conforms_to(Self.E, _FitGroupsRoutingPipeline):
            self.estimator._fit_with_groups(X, y, metadata)
            return
        elif conforms_to(Self.E, FitGroupsRequestProvider):
            var groups = self.estimator.get_fit_groups_request().route(metadata)
            if groups:
                self.estimator.fit_with_groups(
                    X, y, groups=rebind_var[Self.E.FitGroups](groups.take()),
                )
                return
        _ = self.estimator.fit(X, y)

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, G: Copyable & Deinitable,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *,
        groups_metadata: Dict[String, G], metadata: Dict[String, Self.FitMetadataWeight],
        copy_metadata: Dict[String, Bool] = Dict[String, Bool](),
    ) raises -> ref[self] Self where conforms_to(Self, _FitGroupsWeightRoutingPipeline):
        """Route row groups, sample weights and optional training copy flags."""
        _validate_pipeline_groups[False](self, groups_metadata, "fit")
        var keys = self._fit_weight_keys(metadata, "fit")
        var requests = List[Optional[Bool]]()
        if len(copy_metadata) > 0:
            requests = self._fit_copy_requests(copy_metadata, "fit")
        var copy_index = 0
        self._fit_with_groups_and_weights(X, y, groups_metadata, metadata, keys, 0, requests, copy_index)
        return self

    def _fit_with_groups_and_weights[G: Copyable & Deinitable, W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Self.Target,
        groups_metadata: Dict[String, G], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises where conforms_to(Self, _FitGroupsWeightRoutingPipeline):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self._fit_prefix_with_groups_and_weights(
                X, y, groups_metadata, metadata, keys[step], copy_requests, copy_index,
            )
            self._fit_terminal_with_groups_and_weights(
                rebind[Self.E.Input](transformed), y, groups_metadata, metadata, keys, step + 1,
                copy_requests, copy_index,
            )
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _fit_terminal_with_groups_and_weights[G: Copyable & Deinitable, W: Copyable & Deinitable](
        mut self, X: Self.E.Input, y: Self.Target, groups_metadata: Dict[String, G],
        metadata: Dict[String, W], keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises:
        comptime if conforms_to(Self.E, _FitGroupsWeightRoutingPipeline):
            self.estimator._fit_with_groups_and_weights(
                X, y, groups_metadata, metadata, keys, step, copy_requests, copy_index,
            )
        elif conforms_to(Self.E, FitGroupsWeightRouter):
            comptime assert G == Self.E.FitGroups, "pipeline group metadata types must match"
            comptime assert W == Self.E.FitMetadataWeight, "Pipeline.fit metadata requires matching sample-weight types"
            var request = self.estimator.get_fit_groups_request()
            var groups = request.route(groups_metadata)
            self.estimator.fit_with_routed_groups_and_weights(
                X, y, rebind[Dict[String, Self.E.FitMetadataWeight]](metadata),
                groups=rebind_var[Optional[Self.E.FitGroups]](groups^),
            )
        elif conforms_to(Self.E, _FitWeightRoutingPipeline):
            self.estimator._fit_with_routed_training_metadata(
                X, y, metadata, keys, step, copy_requests, copy_index,
            )
        else:
            comptime if conforms_to(Self.E, _FitCopyRoutingPipeline):
                if len(copy_requests) > 0:
                    comptime if conforms_to(Self.E, _FitGroupsRoutingPipeline):
                        var accepted = Set[String]()
                        var slots = List[Optional[Bool]]()
                        _ = self.estimator._resolve_fit_copy(Dict[String, Bool](), accepted, slots)
                        _skip_grouped_copy(slots, copy_requests, copy_index)
                    else:
                        self.estimator._fit_with_copy(X, y, copy_requests, copy_index)
                        return
            if not self._fit_routed_terminal(X, y, metadata, keys, step):
                self._fit_terminal_with_groups(X, y, groups_metadata)

    def _fit_prefix_with_groups_and_weights[G: Copyable & Deinitable, W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Self.Target, groups_metadata: Dict[String, G],
        metadata: Dict[String, W], key: Optional[String],
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.P.Transformed where conforms_to(Self.Target, Copyable & Deinitable):
        comptime if _RoutesPrefixGroups[Self.P, Self.E] and Self.RoutesPrefixFitWeight:
            var target = Optional[Self.Target](y.copy())
            comptime if conforms_to(Self.P, _TrainingGroupsWeightRoutingPipeline):
                # The parent's key list reserves one slot for the entire prefix.
                var used = Set[String]()
                var prefix_keys = List[Optional[String]]()
                _ = self.transformer._resolve_fit_weights(metadata, used, prefix_keys)
                return self.transformer._fit_transform_with_groups_and_weights(
                    X, target, groups_metadata, metadata, prefix_keys, 0, copy_requests, copy_index,
                )
            elif conforms_to(Self.P, _TrainingGroupsWeightRouter):
                return self.transformer._fit_transform_with_routed_groups_and_weights(
                    X, rebind[Optional[Self.P.Target]](target), groups_metadata, metadata, copy_requests, copy_index,
                )
            else:
                comptime assert False, "pipeline prefix must support joint group and weight routing"
        elif Self.RoutesPrefixFitWeight:
            return self._fit_routed_prefix(X, y, metadata, key, copy_requests, copy_index)
        elif _RoutesPrefixGroups[Self.P, Self.E]:
            comptime if _RoutesTrainingCopy[Self.P]:
                if len(copy_requests) > 0:
                    var accepted = Set[String]()
                    var slots = List[Optional[Bool]]()
                    _ = _resolve_training_step_copy(self.transformer, Dict[String, Bool](), accepted, slots)
                    _skip_grouped_copy(slots, copy_requests, copy_index)
            return self._fit_prefix_with_groups(X, y, groups_metadata)
        else:
            if len(copy_requests) > 0:
                return self._fit_prefix_with_copy(X, y, copy_requests, copy_index)
            return _fit_transform(self.transformer, X, y)

    def _fit_weight_key(self) -> String where conforms_to(
        Self.E, WeightedSupervisedEstimator
    ):
        comptime if conforms_to(Self.E, _NamedWeightedPipeline):
            return self.estimator_name + "__" + self.estimator._fit_weight_key()
        else:
            return self.estimator_name + "__sample_weight"

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        metadata: Dict[String, Bool],
    ) raises -> ref[self] Self where conforms_to(Self, _FitCopyRoutingPipeline):
        """Route copy requests to the transforms used while fitting the pipeline."""
        if len(metadata) == 0:
            return self.fit(X, y)
        var requests = self._fit_copy_requests(metadata, "fit")
        var index = 0
        self._fit_with_copy(X, y, requests, index)
        return self

    def _fit_copy_requests(
        self, metadata: Dict[String, Bool], method: String,
    ) raises -> List[Optional[Bool]]:
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_fit_copy(metadata, accepted, requests)
        _validate_copy_metadata(method, len(metadata), len(accepted), unset)
        return requests^

    def _resolve_fit_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        var unset = self._resolve_prefix_training_copy(metadata, accepted, requests)
        comptime if conforms_to(Self.E, _FitCopyRoutingPipeline):
            var final_unset = self.estimator._resolve_fit_copy(metadata, accepted, requests)
            return unset or final_unset
        return unset

    def _resolve_prefix_training_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        self._validate_names()
        return _resolve_training_step_copy(self.transformer, metadata, accepted, requests)

    def _fit_prefix_with_copy[T: Copyable & Deinitable](
        mut self, X: Self.Input, y: T, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.P.Transformed:
        comptime if conforms_to(Self.P, _TrainingCopyRouter):
            var target = Optional[T](None)
            comptime if Self.P.Target == T:
                target = Optional[T](y.copy())
            return _fit_transform_with_training_copy(
                self.transformer, X, target, requests, index,
            )
        elif _RoutesTrainingCopy[Self.P]:
            _fit_transform_fallback_step(self.transformer, X, y)
            return _project_step_with_copy(self.transformer, X, requests, index)
        else:
            return _fit_transform(self.transformer, X, y)

    def _fit_with_copy(
        mut self, X: Self.Input, y: Self.Target,
        requests: List[Optional[Bool]], mut index: Int,
    ) raises where conforms_to(Self, _FitCopyRoutingPipeline):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self._fit_prefix_with_copy(X, y, requests, index)
            ref final_input = rebind[Self.E.Input](transformed)
            comptime if conforms_to(Self.E, _FitCopyRoutingPipeline):
                self.estimator._fit_with_copy(final_input, y, requests, index)
            else:
                _ = self.estimator.fit(final_input, y)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self where conforms_to(
        Self, _FitWeightRoutingPipeline
    ) and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Fit with sample weights requested along the supervised pipeline."""
        if len(metadata) == 0:
            return self.fit(X, y)
        var keys = self._fit_weight_keys(metadata, "fit")
        self._fit_with_routed_weights(X, y, metadata, keys)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        metadata: Dict[String, Self.FitMetadataWeight],
        copy_metadata: Dict[String, Bool],
    ) raises -> ref[self] Self where conforms_to(
        Self, _FitCopyRoutingPipeline & _FitWeightRoutingPipeline
    ) and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Fit with both requested sample weights and prefix transform copy flags."""
        if len(metadata) == 0:
            return self.fit(X, y, metadata=copy_metadata)
        if len(copy_metadata) == 0:
            return self.fit(X, y, metadata=metadata)
        var keys = self._fit_weight_keys(metadata, "fit")
        var requests = self._fit_copy_requests(copy_metadata, "fit")
        var copy_index = 0
        self._fit_with_routed_training_metadata(X, y, metadata, keys, 0, requests, copy_index)
        return self

    def _fit_weight_keys(
        self, metadata: Dict[String, Self.FitMetadataWeight], method: String,
    ) raises -> List[Optional[String]] where conforms_to(
        Self, _FitWeightRoutingPipeline
    ) and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        var used = Set[String]()
        # One slot per prefix in execution order, then the terminal requests.
        var keys = List[Optional[String]]()
        var unset = self._resolve_fit_weights(metadata, used, keys)
        if len(used) != len(metadata):
            raise Error("TypeError: Pipeline." + method + " got unexpected metadata keys")
        if unset:
            raise Error("UnsetMetadataPassedError: sample_weight was not requested")
        return keys^

    def get_fit_weight_requests(self) -> List[SampleWeightRequest] where conforms_to(
        Self, _FitWeightRoutingPipeline
    ):
        var requests = List[SampleWeightRequest]()
        self._append_fit_weight_requests(requests)
        return requests^

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises where conforms_to(Self, _FitWeightRoutingPipeline) and conforms_to(
        Self.FitMetadataWeight, Copyable & Deinitable
    ):
        var used = Set[String]()
        var keys = List[Optional[String]]()
        if self._resolve_fit_weights(metadata, used, keys):
            raise Error("UnsetMetadataPassedError: sample_weight was not requested")
        self._fit_with_routed_weights(X, y, metadata, keys)

    def _append_fit_weight_requests(
        self, mut requests: List[SampleWeightRequest],
    ) where conforms_to(Self, _FitWeightRoutingPipeline):
        comptime if conforms_to(Self.P, FitTransformWeightRouter):
            for request in self.transformer.get_fit_weight_requests():
                requests.append(request.copy())
        elif Self.RoutesPrefixFitWeight and conforms_to(Self.P, FitMetadataRequestProvider):
            requests.append(self.transformer.get_metadata_routing())
        comptime if conforms_to(Self.E, _FitWeightRoutingPipeline):
            self.estimator._append_fit_weight_requests(requests)
        elif conforms_to(Self.E, FitWeightRouter):
            for request in self.estimator.get_fit_weight_requests():
                requests.append(request.copy())
        elif Self.RoutesFinalFitWeight:
            comptime if conforms_to(Self.E, FitScoreMetadataRequestProvider):
                requests.append(self.estimator.get_metadata_routing().fit.copy())
            elif conforms_to(Self.E, FitMetadataRequestProvider):
                requests.append(self.estimator.get_metadata_routing())

    def _resolve_fit_weights[W: Copyable & Deinitable](
        self, metadata: Dict[String, W], mut used: Set[String],
        mut keys: List[Optional[String]],
    ) raises -> Bool where conforms_to(Self, _FitWeightRoutingPipeline):
        self._validate_names()
        var unset = False
        comptime if conforms_to(Self.P, FitTransformWeightRouter):
            var prefix_keys = List[Optional[String]]()
            for request in self.transformer.get_fit_weight_requests():
                if _resolve_fit_weight(request, metadata, used, prefix_keys):
                    unset = True
            keys.append(None)
        elif Self.RoutesPrefixFitWeight and conforms_to(Self.P, FitMetadataRequestProvider):
            unset = _resolve_fit_weight(
                self.transformer.get_metadata_routing(), metadata, used, keys,
            )
        else:
            keys.append(None)

        var final_unset = False
        comptime if conforms_to(Self.E, _FitWeightRoutingPipeline):
            final_unset = self.estimator._resolve_fit_weights(metadata, used, keys)
        elif conforms_to(Self.E, FitWeightRouter):
            for request in self.estimator.get_fit_weight_requests():
                if _resolve_fit_weight(request, metadata, used, keys):
                    final_unset = True
        elif Self.RoutesFinalFitWeight:
            comptime if conforms_to(Self.E, FitScoreMetadataRequestProvider):
                var request = self.estimator.get_metadata_routing()
                final_unset = _resolve_fit_weight(request.fit, metadata, used, keys)
            elif conforms_to(Self.E, FitMetadataRequestProvider):
                final_unset = _resolve_fit_weight(
                    self.estimator.get_metadata_routing(), metadata, used, keys,
                )
        return unset or final_unset

    def _fit_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Self.Target, metadata: Dict[String, W],
        keys: List[Optional[String]],
    ) raises where conforms_to(Self, _FitWeightRoutingPipeline):
        var copy_index = 0
        self._fit_with_routed_training_metadata(
            X, y, metadata, keys, 0, List[Optional[Bool]](), copy_index,
        )

    def _fit_with_routed_training_metadata[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Self.Target, metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises where conforms_to(Self, _FitWeightRoutingPipeline):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self._fit_routed_prefix(
                X, y, metadata, keys[step], copy_requests, copy_index,
            )
            ref final_input = rebind[Self.E.Input](transformed)
            comptime if conforms_to(Self.E, _FitWeightRoutingPipeline):
                self.estimator._fit_with_routed_training_metadata(
                    final_input, y, metadata, keys, step + 1, copy_requests, copy_index,
                )
            else:
                comptime if conforms_to(Self.E, _FitCopyRoutingPipeline):
                    if len(copy_requests) > 0:
                        self.estimator._fit_with_copy(final_input, y, copy_requests, copy_index)
                        return
                if not self._fit_routed_terminal(final_input, y, metadata, keys, step + 1):
                    _ = self.estimator.fit(final_input, y)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _fit_routed_terminal[W: Copyable & Deinitable](
        mut self, X: Self.E.Input, y: Self.Target, metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
    ) raises -> Bool:
        comptime if conforms_to(Self.E, FitWeightRouter):
            comptime assert W == Self.E.FitMetadataWeight, (
                "Pipeline.fit metadata requires matching sample-weight types"
            )
            self.estimator.fit_with_routed_weights(
                X, y, rebind[Dict[String, Self.E.FitMetadataWeight]](metadata),
            )
            return True
        elif Self.RoutesFinalFitWeight and conforms_to(Self.E, WeightedSupervisedEstimator):
            if keys[step]:
                ref weight = metadata[keys[step].value()]
                comptime if W == Self.E.SampleWeight:
                    _ = self.estimator.fit(
                        X, y, sample_weight=rebind[Self.E.SampleWeight](weight),
                    )
                elif Self.E.SampleWeight == List[Float64] and (
                    W == NDArray[DType.float32] or W == NDArray[DType.float64]
                ):
                    comptime dtype = (
                        DType.float32 if W == NDArray[DType.float32] else DType.float64
                    )
                    ref vector = rebind[NDArray[dtype]](weight)
                    if vector.ndim != 1:
                        raise Error("ValueError: sample_weight must be one-dimensional")
                    var values = List[Float64](capacity=vector.size)
                    for i in range(vector.size):
                        values.append(vector[Item(i)].cast[DType.float64]())
                    _ = self.estimator.fit(
                        X, y, sample_weight=rebind[Self.E.SampleWeight](values),
                    )
                else:
                    comptime assert False, (
                        "Pipeline.fit metadata requires compatible sample-weight types"
                    )
                return True
        return False

    def _fit_routed_prefix[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Self.Target, metadata: Dict[String, W],
        key: Optional[String], copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.P.Transformed where conforms_to(Self.Target, Copyable & Deinitable):
        comptime if conforms_to(Self.P, FitTransformWeightRouter):
            comptime assert W == Self.PrefixWeight, (
                "Pipeline.fit metadata requires matching sample-weight types"
            )
            var target = Optional[downcast[Self.P.Target, Movable & Deinitable]](None)
            comptime if Self.P.Target == Self.Target:
                target = rebind_var[Optional[downcast[Self.P.Target, Movable & Deinitable]]](
                    Optional[Self.Target](y.copy())
                )
            else:
                comptime assert conforms_to(Self.P, UnsupervisedEstimator), "pipeline target types must match"
            return _fit_transform_weight_router(
                self.transformer, X, rebind[Optional[Self.P.Target]](target), metadata,
                copy_requests, copy_index,
            )
        elif Self.RoutesPrefixFitWeight:
            comptime assert W == Self.PrefixWeight, (
                "Pipeline.fit metadata requires matching sample-weight types"
            )
            if key:
                comptime if conforms_to(Self.P, WeightedFitTransformer):
                    return self.transformer.fit_transform(
                        X, sample_weight=rebind[Self.P.FitTransformWeight](metadata[key.value()]),
                    )
                elif conforms_to(Self.P, WeightedUnsupervisedEstimator):
                    _ = self.transformer.fit(
                        X, sample_weight=rebind[Self.P.FitWeight](metadata[key.value()]),
                    )
                    comptime if _RoutesTrainingCopy[Self.P]:
                        if len(copy_requests) > 0:
                            return _project_step_with_copy(self.transformer, X, copy_requests, copy_index)
                    return self.transformer.transform(X)
        comptime if _RoutesTrainingCopy[Self.P]:
            if len(copy_requests) > 0:
                return self._fit_prefix_with_copy(X, y, copy_requests, copy_index)
        return _fit_transform(self.transformer, X, y)

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        ref[params_origin] fit_params: Dict[String, Self.SampleWeight],
    ) raises -> ref[self] Self where conforms_to(
        Self.E, WeightedSupervisedEstimator
    ) and conforms_to(Self.SampleWeight, Copyable & Deinitable):
        """Accept the terminal estimator's step-qualified sample_weight key."""
        if len(fit_params) == 0:
            return self.fit(X, y)
        var key = self._fit_weight_key()
        if len(fit_params) != 1 or key not in fit_params:
            raise Error(t"ValueError: Pipeline.fit fit_params expects only '{key}'")
        return self.fit(X, y, sample_weight=fit_params[key])

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return self.estimator.predict(rebind[Self.E.Input](transformed))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def predict(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Prediction where conforms_to(Self, _PredictCopyRoutingPipeline):
        """Route copy requests for intermediate transforms and the final prediction."""
        if len(metadata) == 0:
            return self.predict(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_predict_copy(metadata, accepted, requests)
        _validate_copy_metadata("predict", len(metadata), len(accepted), unset)
        return self._predict_with_copy(X, requests, 0)

    def _resolve_predict_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _PredictCopyRoutingPipeline):
        return _resolve_prediction_copy[mutable_input](
            self.transformer, self.estimator, metadata, accepted, requests,
        )

    def _predict_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Prediction where conforms_to(Self, _PredictCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = step
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return self._finish_predict_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _predict_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Prediction where conforms_to(Self, _PredictCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = step
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return self._finish_predict_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _finish_predict_with_copy(
        self, var transformed: Self.P.Transformed, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Prediction where conforms_to(Self, _PredictCopyRoutingPipeline)
        and conforms_to(Self.P.Transformed, Deinitable):
        return _predict_final_with_copy(
            self.estimator, rebind[Self.E.Input](transformed), requests, step,
        )

    def transform(
        self, X: Self.Input,
    ) raises -> Self.Transformed where conforms_to(Self.E, TransformerMixin):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return rebind_var[Self.Transformed](
                self.estimator.transform(rebind[Self.E.Input](transformed))
            )
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def transform(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Transformed where conforms_to(Self, _ProjectionCopyRoutingPipeline):
        """Route transform copy arguments through the supervised projection chain."""
        if len(metadata) == 0:
            return self.transform(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_projection_copy(metadata, accepted, requests)
        _validate_copy_metadata("transform", len(metadata), len(accepted), unset)
        var index = 0
        return self._project_with_copy(X, requests, index)

    def transform_inplace(
        self, mut X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Transformed where conforms_to(Self, _ProjectionCopyPipeline):
        """Transform while allowing a requesting first step to mutate X."""
        if len(metadata) == 0:
            return self.transform(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_projection_copy[True](metadata, accepted, requests)
        _validate_copy_metadata("transform_inplace", len(metadata), len(accepted), unset)
        var index = 0
        return self._project_mutable_with_copy(X, requests, index)

    def _resolve_projection_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _ProjectionCopyRoutingPipeline):
        var prefix_unset = _resolve_projection_step[mutable_input](
            self.transformer, metadata, accepted, requests,
        )
        var final_unset = _resolve_projection_step[True](self.estimator, metadata, accepted, requests)
        return prefix_unset or final_unset

    def _project_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed where conforms_to(Self, _ProjectionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return self._finish_projection_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _project_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed where conforms_to(Self, _ProjectionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return self._finish_projection_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _finish_projection_with_copy(
        self, var transformed: Self.P.Transformed, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed where conforms_to(Self, _ProjectionCopyRoutingPipeline)
        and conforms_to(Self.P.Transformed, Deinitable):
        ref input = rebind[Self.E.Input](transformed)
        return rebind_var[Self.Transformed](_project_mutable_step_with_copy(
            self.estimator, input, requests, index,
        ))

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed where conforms_to(Self.E, FitTransformer) or conforms_to(
        Self.E, TransformerMixin
    ):
        """Fit and transform both steps with the required supervised target."""
        self._validate_names()
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            if not y:
                raise Error("ValueError: supervised pipeline fit_transform requires y")
            var transformed = _fit_transform(self.transformer, X, y.value())
            return self._fit_transform_final(rebind[Self.E.Input](transformed), y)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _fit_transform_final(
        mut self, X: Self.E.Input, y: Optional[Self.Target],
    ) raises -> Self.Transformed where conforms_to(Self.E, FitTransformer) or conforms_to(
        Self.E, TransformerMixin
    ):
        comptime if conforms_to(Self.E, FitTransformer):
            return rebind_var[Self.Transformed](self.estimator.fit_transform(
                X, rebind[Optional[Self.E.Target]](y),
            ))
        elif conforms_to(Self.E, TransformerMixin):
            _ = self.estimator.fit(X, y.value())
            return rebind_var[Self.Transformed](self.estimator.transform(X))
        else:
            comptime assert False, "pipeline final step must support fit_transform or transform"

    def fit_transform[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, groups_metadata: Dict[String, G],
    ) raises -> Self.Transformed where conforms_to(Self, _TrainingGroupsRoutingPipeline):
        """Route row groups before projecting the training rows."""
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform requires y")
        _validate_pipeline_groups[True](self, groups_metadata, "fit_transform")
        return self._fit_transform_with_groups(X, y, groups_metadata)

    def _fit_transform_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, G],
    ) raises -> Self.Transformed where conforms_to(Self, _TrainingGroupsRoutingPipeline):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self._fit_prefix_with_groups(X, y.value(), metadata)
            return self._fit_transform_final_with_groups(rebind[Self.E.Input](transformed), y, metadata)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _fit_transform_final_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.E.Input, y: Optional[Self.Target], metadata: Dict[String, G],
    ) raises -> Self.Transformed where conforms_to(Self.E, FitTransformer) or conforms_to(Self.E, TransformerMixin):
        comptime if conforms_to(Self.E, _TrainingGroupsRoutingPipeline):
            return rebind_var[Self.Transformed](self.estimator._fit_transform_with_groups(
                X, rebind[Optional[Self.E.Target]](y), metadata,
            ))
        else:
            return self._fit_transform_final(X, y)

    def fit_transform[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, groups_metadata: Dict[String, G], metadata: Dict[String, Self.FitMetadataWeight],
        copy_metadata: Dict[String, Bool] = Dict[String, Bool](),
    ) raises -> Self.Transformed where conforms_to(
        Self, _TrainingGroupsWeightRoutingPipeline
    ) and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Route row groups, sample weights and optional training copy flags before projection."""
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform requires y")
        _validate_pipeline_groups[True](self, groups_metadata, "fit_transform")
        var keys = self._fit_weight_keys(metadata, "fit_transform")
        var requests = List[Optional[Bool]]()
        if len(copy_metadata) > 0:
            comptime if conforms_to(Self, _TrainingCopyRouter):
                requests = self._training_copy_requests(copy_metadata)
            else:
                _validate_copy_metadata("fit_transform", len(copy_metadata), 0, False)
        var copy_index = 0
        return self._fit_transform_with_groups_and_weights(
            X, y, groups_metadata, metadata, keys, 0, requests, copy_index,
        )

    def _fit_transform_with_groups_and_weights[
        T: Copyable & Deinitable, G: Copyable & Deinitable, W: Copyable & Deinitable,
    ](
        mut self, X: Self.Input, target: Optional[T],
        groups_metadata: Dict[String, G], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.Transformed where conforms_to(Self, _TrainingGroupsWeightRoutingPipeline):
        comptime assert T == Self.Target, "pipeline target types must match"
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            ref y = rebind[Optional[Self.Target]](target)
            var transformed = self._fit_prefix_with_groups_and_weights(
                X, y.value(), groups_metadata, metadata, keys[step], copy_requests, copy_index,
            )
            ref final_input = rebind[Self.E.Input](transformed)
            comptime if conforms_to(Self.E, _TrainingGroupsWeightRoutingPipeline):
                return rebind_var[Self.Transformed](self.estimator._fit_transform_with_groups_and_weights(
                    final_input, target, groups_metadata, metadata, keys, step + 1, copy_requests, copy_index,
                ))
            elif conforms_to(Self.E, _TrainingGroupsRoutingPipeline):
                comptime if _RoutesTrainingCopy[Self.E]:
                    if len(copy_requests) > 0:
                        var accepted = Set[String]()
                        var slots = List[Optional[Bool]]()
                        _ = _resolve_training_step_copy(self.estimator, Dict[String, Bool](), accepted, slots)
                        _skip_grouped_copy(slots, copy_requests, copy_index)
                return self._fit_transform_final_with_groups(final_input, y, groups_metadata)
            else:
                return self._fit_transform_final_with_training_metadata(
                    final_input, y, metadata, keys, step + 1, copy_requests, copy_index,
                )
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def get_fit_transform_groups_request(self) -> GroupsRequest where conforms_to(
        Self, FitTransformGroupsRequestProvider
    ):
        return self.transformer.get_fit_transform_groups_request()

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target],
        *, groups: Self.FitTransformGroups,
    ) raises -> Self.Transformed where conforms_to(Self, FitTransformGroupsRequestProvider):
        """Forward groups resolved by a parent to the training prefix."""
        self._validate_names()
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform requires y")
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.fit_transform(
                X, rebind[Optional[Self.P.Target]](y), groups=groups,
            )
            return self._fit_transform_final(rebind[Self.E.Input](transformed), y)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Bool],
    ) raises -> Self.Transformed where conforms_to(Self, _TrainingCopyRouter):
        """Route copy requests to the transforms used to produce training features."""
        if len(metadata) == 0:
            return self.fit_transform(X, y)
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform requires y")
        var requests = self._training_copy_requests(metadata)
        var index = 0
        return self._fit_transform_with_copy(X, y, requests, index)

    def _resolve_training_projection_copy[labeled: Bool](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        var prefix_unset = self._resolve_prefix_training_copy(metadata, accepted, requests)
        var final_unset = _resolve_terminal_training_projection_copy[labeled](
            self.estimator, metadata, accepted, requests,
        )
        return prefix_unset or final_unset

    def _training_copy_requests(
        self, metadata: Dict[String, Bool],
    ) raises -> List[Optional[Bool]] where conforms_to(Self, _TrainingCopyRouter):
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_training_copy(metadata, accepted, requests)
        _validate_copy_metadata("fit_transform", len(metadata), len(accepted), unset)
        return requests^

    def _resolve_training_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _TrainingCopyRouter):
        var unset = self._resolve_prefix_training_copy(metadata, accepted, requests)
        var final_unset = _resolve_training_step_copy(self.estimator, metadata, accepted, requests)
        return unset or final_unset

    def _fit_transform_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed where conforms_to(Self, _TrainingCopyRouter):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            if not y:
                raise Error("ValueError: supervised pipeline fit_transform requires y")
            var transformed = self._fit_prefix_with_copy(X, y.value(), requests, index)
            ref final_input = rebind[Self.E.Input](transformed)
            comptime if conforms_to(Self.E, _TrainingCopyRouter):
                return rebind_var[Self.Transformed](self.estimator._fit_transform_with_copy(
                    final_input, rebind[Optional[Self.E.Target]](y), requests, index,
                ))
            elif conforms_to(Self.E, TransformerMixin) and _RoutesTrainingCopy[Self.E]:
                _ = self.estimator.fit(final_input, y.value())
                return rebind_var[Self.Transformed](
                    _project_step_with_copy(self.estimator, final_input, requests, index),
                )
            else:
                return self._fit_transform_final(final_input, y)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.Transformed where conforms_to(
        Self, _FitTransformWeightRoutingPipeline & _FitWeightRoutingPipeline
    ) and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Route sample weights through the supervised training projection."""
        if len(metadata) == 0:
            return self.fit_transform(X, y)
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform requires y")
        var keys = self._fit_weight_keys(metadata, "fit_transform")
        var copy_index = 0
        return self._fit_transform_with_training_metadata(
            X, y, metadata, keys, 0, List[Optional[Bool]](), copy_index,
        )

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight], copy_metadata: Dict[String, Bool],
    ) raises -> Self.Transformed where conforms_to(
        Self, _FitTransformWeightRoutingPipeline & _FitWeightRoutingPipeline & _TrainingCopyRouter
    ) and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Route sample weights and copy requests in one supervised training projection."""
        if len(metadata) == 0:
            return self.fit_transform(X, y, metadata=copy_metadata)
        if len(copy_metadata) == 0:
            return self.fit_transform(X, y, metadata=metadata)
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform requires y")
        var keys = self._fit_weight_keys(metadata, "fit_transform")
        var requests = self._training_copy_requests(copy_metadata)
        var copy_index = 0
        return self._fit_transform_with_training_metadata(
            X, y, metadata, keys, 0, requests, copy_index,
        )

    def _fit_transform_with_training_metadata[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.Transformed where conforms_to(Self, _FitTransformWeightRoutingPipeline):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = self._fit_routed_prefix(
                X, y.value(), metadata, keys[step], copy_requests, copy_index,
            )
            ref final_input = rebind[Self.E.Input](transformed)
            return self._fit_transform_final_with_training_metadata(
                final_input, y, metadata, keys, step + 1, copy_requests, copy_index,
            )
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _fit_transform_final_with_training_metadata[W: Copyable & Deinitable](
        mut self, final_input: Self.E.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.Transformed where conforms_to(Self.E, FitTransformer) or conforms_to(Self.E, TransformerMixin):
        comptime if conforms_to(Self.E, _FitTransformWeightRoutingPipeline):
            return rebind_var[Self.Transformed](self.estimator._fit_transform_with_training_metadata(
                final_input, rebind[Optional[Self.E.Target]](y), metadata, keys, step,
                copy_requests, copy_index,
            ))
        else:
            var fitted_with_weights = False
            comptime if conforms_to(Self.E, TransformerMixin):
                fitted_with_weights = self._fit_routed_terminal(
                    final_input, y.value(), metadata, keys, step,
                )
            comptime if conforms_to(Self.E, _TrainingCopyRouter):
                if not fitted_with_weights and len(copy_requests) > 0:
                    return rebind_var[Self.Transformed](self.estimator._fit_transform_with_copy(
                        final_input, rebind[Optional[Self.E.Target]](y), copy_requests, copy_index,
                    ))
            elif conforms_to(Self.E, TransformerMixin) and _RoutesTrainingCopy[Self.E]:
                if len(copy_requests) > 0:
                    if not fitted_with_weights:
                        _ = self.estimator.fit(final_input, y.value())
                    return rebind_var[Self.Transformed](_project_step_with_copy(
                        self.estimator, final_input, copy_requests, copy_index,
                    ))
            comptime if conforms_to(Self.E, TransformerMixin):
                if fitted_with_weights:
                    return rebind_var[Self.Transformed](self.estimator.transform(final_input))
            return self._fit_transform_final(final_input, y)

    def fit_transform_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
    ) raises -> Self.Transformed where conforms_to(Self, FitTransformWeightRouter):
        """Use this pipeline's fit requests from a parent-validated dictionary."""
        var copy_index = 0
        return self._fit_transform_with_copy_and_weights(
            X, y, metadata, List[Optional[Bool]](), copy_index,
        )

    def _fit_transform_with_copy_and_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.Transformed where conforms_to(Self, FitTransformWeightRouter):
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform requires y")
        var used = Set[String]()
        var keys = List[Optional[String]]()
        if self._resolve_fit_weights(metadata, used, keys):
            raise Error("UnsetMetadataPassedError: sample_weight was not requested")
        return self._fit_transform_with_training_metadata(
            X, y, metadata, keys, 0, copy_requests, copy_index,
        )

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self where (
        _SupportsOutputConfiguration[Self.P] or _SupportsOutputConfiguration[Self.E]
    ):
        """Configure the public transform container of each supporting step."""
        _set_step_output(self.transformer, transform)
        _set_step_output(self.estimator, transform)
        return self

    def transform_output(
        self, X: Self.Input,
    ) raises -> Self.TransformOutput where conforms_to(Self.E, TransformOutputProvider):
        """Transform the prefix and return the selected final output."""
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return self.estimator.transform_output(rebind[Self.E.Input](transformed))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def transform_output(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputProjectionCopyRoutingPipeline):
        """Route copy requests and return the selected final output."""
        if len(metadata) == 0:
            return self.transform_output(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_output_projection_copy(metadata, accepted, requests)
        _validate_copy_metadata("transform_output", len(metadata), len(accepted), unset)
        var index = 0
        return self._project_output_with_copy(X, requests, index)

    def transform_output_inplace(
        self, mut X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputProjectionCopyRoutingPipeline):
        """Return the selected output, allowing a requesting first step to mutate X."""
        if len(metadata) == 0:
            return self.transform_output(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_output_projection_copy[True](metadata, accepted, requests)
        _validate_copy_metadata("transform_output_inplace", len(metadata), len(accepted), unset)
        var index = 0
        return self._project_output_mutable_with_copy(X, requests, index)

    def _resolve_output_projection_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _OutputProjectionCopyRoutingPipeline):
        var prefix_unset = _resolve_projection_step[mutable_input](
            self.transformer, metadata, accepted, requests,
        )
        var final_unset = _resolve_output_projection_step(
            self.estimator, metadata, accepted, requests,
        )
        return prefix_unset or final_unset

    def _project_output_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputProjectionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return _project_output_step_with_copy(
                self.estimator, rebind[Self.E.Input](transformed), requests, index,
            )
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _project_output_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputProjectionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return _project_output_step_with_copy(
                self.estimator, rebind[Self.E.Input](transformed), requests, index,
            )
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput where conforms_to(Self.E, ConfigurableTransformOutput):
        """Fit the pipeline and return the selected final output."""
        self._validate_names()
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            if not y:
                raise Error("ValueError: supervised pipeline fit_transform_output requires y")
            var transformed = _fit_transform(self.transformer, X, y.value())
            return self.estimator.fit_transform_output(
                rebind[Self.E.Input](transformed), rebind[Optional[Self.E.Target]](y),
            )
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit_transform_output[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, groups_metadata: Dict[String, G],
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputTrainingGroupsRouter):
        """Route row groups before projecting the training rows."""
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform_output requires y")
        _validate_pipeline_groups[True](self, groups_metadata, "fit_transform_output")
        return self._fit_transform_output_with_groups(X, y, groups_metadata)

    def fit_transform_output[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, groups_metadata: Dict[String, G], metadata: Dict[String, Self.FitMetadataWeight],
        copy_metadata: Dict[String, Bool] = Dict[String, Bool](),
    ) raises -> Self.TransformOutput where conforms_to(
        Self, _OutputTrainingGroupsWeightRouter
    ) and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Route row groups, fit weights and copy flags before projecting training rows."""
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform_output requires y")
        _validate_pipeline_groups[True](self, groups_metadata, "fit_transform_output")
        var keys = self._fit_weight_keys(metadata, "fit_transform_output")
        var requests = List[Optional[Bool]]()
        if len(copy_metadata) > 0:
            comptime if conforms_to(Self, _OutputTrainingCopyRouter):
                requests = _training_projection_copy_requests[False](self, copy_metadata, "fit_transform_output")
            else:
                _validate_copy_metadata("fit_transform_output", len(copy_metadata), 0, False)
        var copy_index = 0
        return self._fit_transform_output_with_groups_and_weights(
            X, y, groups_metadata, metadata, keys, 0, requests, copy_index,
        )

    def _fit_transform_output_with_groups_and_weights[G: Copyable & Deinitable, W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target],
        groups_metadata: Dict[String, G], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputTrainingGroupsWeightRouter):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = self._fit_prefix_with_groups_and_weights(
                X, y.value(), groups_metadata, metadata, keys[step], copy_requests, copy_index,
            )
            ref final_input = rebind[Self.E.Input](transformed)
            ref final_target = rebind[Optional[Self.E.Target]](y)
            comptime if conforms_to(Self.E, _OutputTrainingGroupsWeightRouter):
                return self.estimator._fit_transform_output_with_groups_and_weights(
                    final_input, final_target, groups_metadata, metadata, keys, step + 1, copy_requests, copy_index,
                )
            elif conforms_to(Self.E, _OutputTrainingGroupsRouter):
                if len(copy_requests) > 0:
                    var accepted = Set[String]()
                    var slots = List[Optional[Bool]]()
                    _ = _resolve_terminal_training_projection_copy[False](
                        self.estimator, Dict[String, Bool](), accepted, slots,
                    )
                    _skip_grouped_copy(slots, copy_requests, copy_index)
                return self.estimator._fit_transform_output_with_groups(
                    final_input, final_target, groups_metadata,
                )
            else:
                return self._fit_transform_output_terminal_with_training_metadata(
                    final_input, y, metadata, keys, step + 1, copy_requests, copy_index,
                )
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _fit_transform_output_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, G],
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputTrainingGroupsRouter):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = self._fit_prefix_with_groups(X, y.value(), metadata)
            ref final_input = rebind[Self.E.Input](transformed)
            ref final_target = rebind[Optional[Self.E.Target]](y)
            comptime if conforms_to(Self.E, _OutputTrainingGroupsRouter):
                return self.estimator._fit_transform_output_with_groups(
                    final_input, final_target, metadata,
                )
            else:
                return self.estimator.fit_transform_output(final_input, final_target)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Bool],
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputTrainingCopyRouter):
        """Route copy requests to the transforms used during training."""
        if len(metadata) == 0:
            return self.fit_transform_output(X, y)
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform_output requires y")
        var requests = _training_projection_copy_requests[False](self, metadata, "fit_transform_output")
        var index = 0
        return self._fit_transform_output_with_copy(X, y, requests, index)

    def _fit_transform_output_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputTrainingCopyRouter):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = self._fit_prefix_with_copy(X, y.value(), requests, index)
            ref final_input = rebind[Self.E.Input](transformed)
            ref final_target = rebind[Optional[Self.E.Target]](y)
            comptime if conforms_to(Self.E, _OutputTrainingCopyRouter):
                return self.estimator._fit_transform_output_with_copy(
                    final_input, final_target, requests, index,
                )
            else:
                return self.estimator.fit_transform_output(final_input, final_target)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.TransformOutput where conforms_to(
        Self, _OutputFitTransformWeightRoutingPipeline & _FitWeightRoutingPipeline
    ) and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Route fit weights and return the selected final training output."""
        if len(metadata) == 0:
            return self.fit_transform_output(X, y)
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform_output requires y")
        var keys = self._fit_weight_keys(metadata, "fit_transform_output")
        var copy_index = 0
        return self._fit_transform_output_with_routed_weights(
            X, y, metadata, keys, 0, List[Optional[Bool]](), copy_index,
        )

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight], copy_metadata: Dict[String, Bool],
    ) raises -> Self.TransformOutput where conforms_to(
        Self, _OutputFitTransformWeightRoutingPipeline
        & _FitWeightRoutingPipeline & _OutputTrainingCopyRouter
    ) and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Route fit weights and copy requests before returning the training projection."""
        if len(metadata) == 0:
            return self.fit_transform_output(X, y, metadata=copy_metadata)
        if len(copy_metadata) == 0:
            return self.fit_transform_output(X, y, metadata=metadata)
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform_output requires y")
        var keys = self._fit_weight_keys(metadata, "fit_transform_output")
        var requests = _training_projection_copy_requests[False](self, copy_metadata, "fit_transform_output")
        var copy_index = 0
        return self._fit_transform_output_with_routed_weights(
            X, y, metadata, keys, 0, requests, copy_index,
        )

    def _fit_transform_output_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputFitTransformWeightRoutingPipeline):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = self._fit_routed_prefix(
                X, y.value(), metadata, keys[step], copy_requests, copy_index,
            )
            return self._fit_transform_output_terminal_with_training_metadata(
                rebind[Self.E.Input](transformed), y, metadata, keys, step + 1,
                copy_requests, copy_index,
            )
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _fit_transform_output_terminal_with_training_metadata[W: Copyable & Deinitable](
        mut self, final_input: Self.E.Input, y: Optional[Self.Target],
        metadata: Dict[String, W], keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputFitTransformWeightRoutingPipeline) and conforms_to(
        Self.Target, Copyable & Deinitable
    ):
        ref final_target = rebind[Optional[Self.E.Target]](y)
        comptime if conforms_to(Self.E, _OutputFitTransformWeightRoutingPipeline):
            return self.estimator._fit_transform_output_with_routed_weights(
                final_input, final_target, metadata, keys, step,
                copy_requests, copy_index,
            )
        else:
            if self._fit_routed_terminal(final_input, y.value(), metadata, keys, step):
                return self.estimator.transform_output(final_input)
            comptime if conforms_to(Self.E, _OutputTrainingCopyRouter):
                if len(copy_requests) > 0:
                    return self.estimator._fit_transform_output_with_copy(
                        final_input, final_target,
                        copy_requests, copy_index,
                    )
            return self.estimator.fit_transform_output(final_input, final_target)

    def transform_table(
        self, X: Self.Input,
    ) raises -> Self.LabeledOutput where conforms_to(Self.E, LabeledTransform):
        """Transform the prefix and let the final step label its output."""
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return self.estimator.transform_table(rebind[Self.E.Input](transformed))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def transform_table(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledProjectionCopyRoutingPipeline):
        """Route transform copy arguments through the supervised labeled projection chain."""
        if len(metadata) == 0:
            return self.transform_table(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_labeled_projection_copy(metadata, accepted, requests)
        _validate_copy_metadata("transform_table", len(metadata), len(accepted), unset)
        var index = 0
        return self._project_table_with_copy(X, requests, index)

    def transform_table_inplace(
        self, mut X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledProjectionCopyRoutingPipeline):
        """Return the labeled output, allowing a requesting first step to mutate X."""
        if len(metadata) == 0:
            return self.transform_table(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_labeled_projection_copy[True](metadata, accepted, requests)
        _validate_copy_metadata("transform_table_inplace", len(metadata), len(accepted), unset)
        var index = 0
        return self._project_mutable_table_with_copy(X, requests, index)

    def _resolve_labeled_projection_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _LabeledProjectionCopyRoutingPipeline):
        var prefix_unset = _resolve_projection_step[mutable_input](
            self.transformer, metadata, accepted, requests,
        )
        var final_unset = _resolve_labeled_projection_step(
            self.estimator, metadata, accepted, requests,
        )
        return prefix_unset or final_unset

    def _project_table_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledProjectionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return _project_table_step_with_copy(
                self.estimator, rebind[Self.E.Input](transformed), requests, index,
            )
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _project_mutable_table_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledProjectionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return _project_table_step_with_copy(
                self.estimator, rebind[Self.E.Input](transformed), requests, index,
            )
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput where conforms_to(Self.E, LabeledTransformer):
        """Fit and transform the prefix, then fit and project with labeled output."""
        self._validate_names()
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            if not y:
                raise Error("ValueError: supervised pipeline fit_transform_table requires y")
            var transformed = _fit_transform(self.transformer, X, y.value())
            return self.estimator.fit_transform_table(
                rebind[Self.E.Input](transformed), rebind[Optional[Self.E.Target]](y),
            )
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit_transform_table[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, groups_metadata: Dict[String, G],
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledTrainingGroupsRouter):
        """Route row groups before projecting the training rows."""
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform_table requires y")
        _validate_pipeline_groups[True](self, groups_metadata, "fit_transform_table")
        return self._fit_transform_table_with_groups(X, y, groups_metadata)

    def fit_transform_table[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, groups_metadata: Dict[String, G], metadata: Dict[String, Self.FitMetadataWeight],
        copy_metadata: Dict[String, Bool] = Dict[String, Bool](),
    ) raises -> Self.LabeledOutput where conforms_to(
        Self, _LabeledTrainingGroupsWeightRouter
    ) and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Route row groups, fit weights and copy flags before projecting training rows."""
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform_table requires y")
        _validate_pipeline_groups[True](self, groups_metadata, "fit_transform_table")
        var keys = self._fit_weight_keys(metadata, "fit_transform_table")
        var requests = List[Optional[Bool]]()
        if len(copy_metadata) > 0:
            comptime if conforms_to(Self, _LabeledTrainingCopyRouter):
                requests = _training_projection_copy_requests[True](self, copy_metadata, "fit_transform_table")
            else:
                _validate_copy_metadata("fit_transform_table", len(copy_metadata), 0, False)
        var copy_index = 0
        return self._fit_transform_table_with_groups_and_weights(
            X, y, groups_metadata, metadata, keys, 0, requests, copy_index,
        )

    def _fit_transform_table_with_groups_and_weights[G: Copyable & Deinitable, W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target],
        groups_metadata: Dict[String, G], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledTrainingGroupsWeightRouter):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = self._fit_prefix_with_groups_and_weights(
                X, y.value(), groups_metadata, metadata, keys[step], copy_requests, copy_index,
            )
            ref final_input = rebind[Self.E.Input](transformed)
            ref final_target = rebind[Optional[Self.E.Target]](y)
            comptime if conforms_to(Self.E, _LabeledTrainingGroupsWeightRouter):
                return self.estimator._fit_transform_table_with_groups_and_weights(
                    final_input, final_target, groups_metadata, metadata, keys, step + 1, copy_requests, copy_index,
                )
            elif conforms_to(Self.E, _LabeledTrainingGroupsRouter):
                if len(copy_requests) > 0:
                    var accepted = Set[String]()
                    var slots = List[Optional[Bool]]()
                    _ = _resolve_terminal_training_projection_copy[True](
                        self.estimator, Dict[String, Bool](), accepted, slots,
                    )
                    _skip_grouped_copy(slots, copy_requests, copy_index)
                return self.estimator._fit_transform_table_with_groups(
                    final_input, final_target, groups_metadata,
                )
            else:
                return self._fit_transform_table_terminal_with_training_metadata(
                    final_input, y, metadata, keys, step + 1, copy_requests, copy_index,
                )
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _fit_transform_table_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, G],
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledTrainingGroupsRouter):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = self._fit_prefix_with_groups(X, y.value(), metadata)
            ref final_input = rebind[Self.E.Input](transformed)
            ref final_target = rebind[Optional[Self.E.Target]](y)
            comptime if conforms_to(Self.E, _LabeledTrainingGroupsRouter):
                return self.estimator._fit_transform_table_with_groups(
                    final_input, final_target, metadata,
                )
            else:
                return self.estimator.fit_transform_table(final_input, final_target)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Bool],
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledTrainingCopyRouter):
        """Route copy requests to the transforms used during training."""
        if len(metadata) == 0:
            return self.fit_transform_table(X, y)
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform_table requires y")
        var requests = _training_projection_copy_requests[True](self, metadata, "fit_transform_table")
        var index = 0
        return self._fit_transform_table_with_copy(X, y, requests, index)

    def _fit_transform_table_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledTrainingCopyRouter):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = self._fit_prefix_with_copy(X, y.value(), requests, index)
            ref final_input = rebind[Self.E.Input](transformed)
            ref final_target = rebind[Optional[Self.E.Target]](y)
            comptime if conforms_to(Self.E, _LabeledTrainingCopyRouter):
                return self.estimator._fit_transform_table_with_copy(
                    final_input, final_target, requests, index,
                )
            else:
                return self.estimator.fit_transform_table(final_input, final_target)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.LabeledOutput where conforms_to(
        Self, _LabeledFitTransformWeightRoutingPipeline & _FitWeightRoutingPipeline
    ) and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Route sample weights through the supervised training projection."""
        if len(metadata) == 0:
            return self.fit_transform_table(X, y)
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform_table requires y")
        var keys = self._fit_weight_keys(metadata, "fit_transform_table")
        var copy_index = 0
        return self._fit_transform_table_with_routed_weights(
            X, y, metadata, keys, 0, List[Optional[Bool]](), copy_index,
        )

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight], copy_metadata: Dict[String, Bool],
    ) raises -> Self.LabeledOutput where conforms_to(
        Self, _LabeledFitTransformWeightRoutingPipeline
        & _FitWeightRoutingPipeline & _LabeledTrainingCopyRouter
    ) and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Route fit weights and copy requests before returning the training projection."""
        if len(metadata) == 0:
            return self.fit_transform_table(X, y, metadata=copy_metadata)
        if len(copy_metadata) == 0:
            return self.fit_transform_table(X, y, metadata=metadata)
        if not y:
            raise Error("ValueError: supervised pipeline fit_transform_table requires y")
        var keys = self._fit_weight_keys(metadata, "fit_transform_table")
        var requests = _training_projection_copy_requests[True](self, copy_metadata, "fit_transform_table")
        var copy_index = 0
        return self._fit_transform_table_with_routed_weights(
            X, y, metadata, keys, 0, requests, copy_index,
        )

    def _fit_transform_table_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledFitTransformWeightRoutingPipeline):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = self._fit_routed_prefix(
                X, y.value(), metadata, keys[step], copy_requests, copy_index,
            )
            return self._fit_transform_table_terminal_with_training_metadata(
                rebind[Self.E.Input](transformed), y, metadata, keys, step + 1,
                copy_requests, copy_index,
            )
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _fit_transform_table_terminal_with_training_metadata[W: Copyable & Deinitable](
        mut self, final_input: Self.E.Input, y: Optional[Self.Target],
        metadata: Dict[String, W], keys: List[Optional[String]], step: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledFitTransformWeightRoutingPipeline) and conforms_to(
        Self.Target, Copyable & Deinitable
    ):
        ref final_target = rebind[Optional[Self.E.Target]](y)
        comptime if conforms_to(Self.E, _LabeledFitTransformWeightRoutingPipeline):
            return rebind_var[Self.LabeledOutput](self.estimator._fit_transform_table_with_routed_weights(
                final_input, final_target, metadata, keys, step,
                copy_requests, copy_index,
            ))
        else:
            if self._fit_routed_terminal(final_input, y.value(), metadata, keys, step):
                return self.estimator.transform_table(final_input)
            comptime if conforms_to(Self.E, _LabeledTrainingCopyRouter):
                if len(copy_requests) > 0:
                    return self.estimator._fit_transform_table_with_copy(
                        final_input, final_target,
                        copy_requests, copy_index,
                    )
            return self.estimator.fit_transform_table(final_input, final_target)

    def score(
        self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64 where conforms_to(Self.E, SupervisedScorer):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return self.estimator.score(rebind[Self.E.Input](transformed), y,
                                        rebind[Optional[Self.E.SampleWeight]](sample_weight))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
        *,
        copy_metadata: Dict[String, Bool],
    ) raises -> Float64 where conforms_to(Self, _ScoreCopyRoutingPipeline):
        """Route transform copy arguments through the supervised scoring chain."""
        if len(copy_metadata) == 0:
            return self.score(X, y, sample_weight)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_score_copy(copy_metadata, accepted, requests)
        _validate_copy_metadata("score", len(copy_metadata), len(accepted), unset)
        return self._score_with_copy(X, y, sample_weight, requests, 0)

    def _resolve_score_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _ScoreCopyRoutingPipeline):
        var unset = _resolve_projection_step[mutable_input](
            self.transformer, metadata, accepted, requests,
        )
        comptime if conforms_to(Self.E, _ScoreCopyRoutingPipeline):
            var nested_unset = self.estimator._resolve_score_copy[True](
                metadata, accepted, requests,
            )
            return unset or nested_unset
        return unset

    def _score_with_copy(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
        requests: List[Optional[Bool]], step: Int,
    ) raises -> Float64 where conforms_to(Self, _ScoreCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = step
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return self._finish_score_with_copy(transformed^, y, sample_weight, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _score_mutable_with_copy(
        self, mut X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
        requests: List[Optional[Bool]], step: Int,
    ) raises -> Float64 where conforms_to(Self, _ScoreCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = step
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return self._finish_score_with_copy(transformed^, y, sample_weight, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _finish_score_with_copy(
        self, var transformed: Self.P.Transformed,
        y: Self.Target, sample_weight: Optional[Self.SampleWeight], requests: List[Optional[Bool]], step: Int,
    ) raises -> Float64 where conforms_to(Self, _ScoreCopyRoutingPipeline)
        and conforms_to(Self.P.Transformed, Deinitable):
        ref input = rebind[Self.E.Input](transformed)
        comptime if conforms_to(Self.E, _ScoreCopyRoutingPipeline):
            return self.estimator._score_mutable_with_copy(
                input, y,
                rebind[Optional[Self.E.SampleWeight]](sample_weight), requests, step,
            )
        else:
            return self.estimator.score(
                input, y,
                rebind[Optional[Self.E.SampleWeight]](sample_weight),
            )

    def _score_weight_request(self) -> SampleWeightRequest where conforms_to(
        Self.E, SupervisedScorer
    ) and (
        conforms_to(Self.E, FitScoreMetadataRequestProvider) or conforms_to(Self.E, _ScoreRoutingPipeline)
    ):
        comptime if conforms_to(Self.E, _ScoreRoutingPipeline):
            return self.estimator._score_weight_request()
        elif conforms_to(Self.E, FitScoreMetadataRequestProvider):
            return self.estimator.get_metadata_routing().score.copy()
        else:
            comptime assert False, "terminal scorer must expose a score-weight request"

    def score(
        self, X: Self.Input, y: Self.Target,
        *, metadata: Dict[String, Self.SampleWeight],
    ) raises -> Float64 where conforms_to(Self, _ScoreRoutingPipeline) and conforms_to(
        Self.SampleWeight, Copyable & Deinitable,
    ):
        """Route weights to the terminal scorer before transforming X."""
        check_is_fitted(self)
        var weights = self._route_score_weights(metadata)
        return self.score(X, y, sample_weight=weights^)

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        *,
        copy_metadata: Dict[String, Bool],
        metadata: Dict[String, Self.SampleWeight],
    ) raises -> Float64 where conforms_to(
        Self, _ScoreCopyRoutingPipeline
    ) and conforms_to(Self, _ScoreRoutingPipeline) and conforms_to(
        Self.SampleWeight, Copyable & Deinitable,
    ):
        """Route copy to requesting prefixes and weights to the terminal scorer."""
        check_is_fitted(self)
        var weights = self._route_score_weights(metadata)
        return self.score(X, y, sample_weight=weights^, copy_metadata=copy_metadata)

    def _route_score_weights(
        self, metadata: Dict[String, Self.SampleWeight],
    ) raises -> Optional[Self.SampleWeight] where conforms_to(
        Self, _ScoreRoutingPipeline
    ) and conforms_to(Self.SampleWeight, Copyable & Deinitable):
        return _resolve_score_weight(self._score_weight_request(), metadata)

    def _resolve_inference_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        var unset = _resolve_projection_step[mutable_input](
            self.transformer, metadata, accepted, requests,
        )
        comptime if conforms_to(Self.E, _InferenceCopyRoutingPipeline):
            var nested_unset = self.estimator._resolve_inference_copy[True](
                metadata, accepted, requests,
            )
            return unset or nested_unset
        return unset

    def _inference_copy_requests(
        self, metadata: Dict[String, Bool], method: String,
    ) raises -> List[Optional[Bool]]:
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_inference_copy(metadata, accepted, requests)
        _validate_copy_metadata(method, len(metadata), len(accepted), unset)
        return requests^

    def has_predict_proba(self) raises -> Bool where conforms_to(Self.E, ProbabilityAvailability):
        return self.estimator.has_predict_proba()

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.E, ProbabilityPredictor):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return rebind_var[Self.Probabilities](self.estimator.predict_proba(rebind[Self.E.Input](transformed)))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def predict_proba(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Probabilities where conforms_to(Self, _ProbabilityCopyRoutingPipeline):
        """Route transform copy requests before final inference."""
        if len(metadata) == 0:
            return self.predict_proba(X)
        var requests = self._inference_copy_requests(metadata, "predict_proba")
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = 0
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return self._finish_predict_proba_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _predict_proba_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Probabilities where conforms_to(Self, _ProbabilityCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = step
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return self._finish_predict_proba_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _finish_predict_proba_with_copy(
        self, var transformed: Self.P.Transformed, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Probabilities where conforms_to(Self, _ProbabilityCopyRoutingPipeline)
        and conforms_to(Self.P.Transformed, Deinitable):
        ref input = rebind[Self.E.Input](transformed)
        comptime if conforms_to(Self.E, _ProbabilityCopyRoutingPipeline):
            return rebind_var[Self.Probabilities](
                self.estimator._predict_proba_mutable_with_copy(input, requests, step)
            )
        else:
            return rebind_var[Self.Probabilities](self.estimator.predict_proba(input))

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.E, LogProbabilityPredictor):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return rebind_var[Self.Probabilities](self.estimator.predict_log_proba(rebind[Self.E.Input](transformed)))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def predict_log_proba(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Probabilities where conforms_to(Self, _LogProbabilityCopyRoutingPipeline):
        """Route transform copy requests before final inference."""
        if len(metadata) == 0:
            return self.predict_log_proba(X)
        var requests = self._inference_copy_requests(metadata, "predict_log_proba")
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = 0
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return self._finish_predict_log_proba_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _predict_log_proba_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Probabilities where conforms_to(Self, _LogProbabilityCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = step
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return self._finish_predict_log_proba_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _finish_predict_log_proba_with_copy(
        self, var transformed: Self.P.Transformed, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Probabilities where conforms_to(Self, _LogProbabilityCopyRoutingPipeline)
        and conforms_to(Self.P.Transformed, Deinitable):
        ref input = rebind[Self.E.Input](transformed)
        comptime if conforms_to(Self.E, _LogProbabilityCopyRoutingPipeline):
            return rebind_var[Self.Probabilities](
                self.estimator._predict_log_proba_mutable_with_copy(input, requests, step)
            )
        else:
            return rebind_var[Self.Probabilities](self.estimator.predict_log_proba(input))

    def decision_function(self, X: Self.Input) raises -> Self.Decision where conforms_to(Self.E, DecisionFunction):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return rebind_var[Self.Decision](self.estimator.decision_function(rebind[Self.E.Input](transformed)))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def decision_function(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Decision where conforms_to(Self, _DecisionCopyRoutingPipeline):
        """Route transform copy requests before final inference."""
        if len(metadata) == 0:
            return self.decision_function(X)
        var requests = self._inference_copy_requests(metadata, "decision_function")
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = 0
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return self._finish_decision_function_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _decision_function_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Decision where conforms_to(Self, _DecisionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = step
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return self._finish_decision_function_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _finish_decision_function_with_copy(
        self, var transformed: Self.P.Transformed, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Decision where conforms_to(Self, _DecisionCopyRoutingPipeline)
        and conforms_to(Self.P.Transformed, Deinitable):
        ref input = rebind[Self.E.Input](transformed)
        comptime if conforms_to(Self.E, _DecisionCopyRoutingPipeline):
            return rebind_var[Self.Decision](
                self.estimator._decision_function_mutable_with_copy(input, requests, step)
            )
        else:
            return rebind_var[Self.Decision](self.estimator.decision_function(input))

    def score_samples(self, X: Self.Input) raises -> Self.SampleScores where conforms_to(Self.E, SampleScorer):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return rebind_var[Self.SampleScores](self.estimator.score_samples(rebind[Self.E.Input](transformed)))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"


def _fit_optional_step[P: TransformerMixin & UnsupervisedEstimator, T: Copyable & Deinitable](
    mut step: P, X: P.Input, y: Optional[T],
) raises -> P.Transformed:
    comptime if P.Target == T:
        return _fit_optional_transform(step, X, rebind[Optional[P.Target]](y))
    else:
        var none = Optional[downcast[P.Target, Movable & Deinitable]](None)
        return _fit_optional_transform(step, X, rebind[Optional[P.Target]](none))


def _fit_optional_transform[P: TransformerMixin & UnsupervisedEstimator](
    mut step: P, X: P.Input, y: Optional[P.Target],
) raises -> P.Transformed:
    comptime if conforms_to(P, FitTransformer):
        return step.fit_transform(X, rebind[Optional[P.Target]](y))
    else:
        _ = step.fit(X, y)
        return step.transform(X)


def _fit_optional_step_with_copy[
    P: TransformerMixin & UnsupervisedEstimator, T: Copyable & Deinitable,
](
    mut step: P, X: P.Input, y: Optional[T],
    requests: List[Optional[Bool]], mut index: Int,
) raises -> P.Transformed:
    comptime if conforms_to(P, _TrainingCopyRouter):
        return rebind_var[P.Transformed](
            _fit_transform_with_training_copy(step, X, y, requests, index)
        )
    elif _RoutesTrainingCopy[P]:
        comptime if P.Target == T:
            _ = step.fit(X, rebind[Optional[P.Target]](y))
        else:
            var none = Optional[downcast[P.Target, Movable & Deinitable]](None)
            _ = step.fit(X, rebind[Optional[P.Target]](none))
        return _project_step_with_copy(step, X, requests, index)
    else:
        return _fit_optional_step(step, X, y)


trait _OptionalFitCopyRouter(UnsupervisedEstimator):
    def _resolve_fit_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool: ...

    def _fit_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises: ...


trait _OptionalFitWeightRoutingPipeline(UnsupervisedEstimator):
    comptime FitMetadataWeight: AnyType
    comptime RoutesFitTransformWeight: Bool
    comptime ProjectionFitMetadataWeight: AnyType
    comptime RoutesProjectionFitWeight: Bool
    comptime TerminalFitMetadataWeight: AnyType
    comptime RoutesTerminalFitWeight: Bool

    def _append_training_weight_requests(self, mut requests: List[SampleWeightRequest]):
        ...

    def _resolve_training_weights[projection: Bool, W: Copyable & Deinitable, terminal_fit: Bool = False](
        self, metadata: Dict[String, W], mut used: Set[String],
        mut keys: List[Optional[String]],
    ) raises -> Bool:
        ...

    def _fit_optional_routed[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], mut index: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises:
        ...


trait _OptionalRoutedFitTransformer(FitTransformer):
    def _fit_transform_optional_routed[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], mut index: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.Transformed:
        ...


def _validate_training_weight_keys(method: String, supplied: Int, used: Int, unset: Bool) raises:
    if used != supplied:
        raise Error("TypeError: Pipeline." + method + " got unexpected metadata keys")
    if unset:
        raise Error("UnsetMetadataPassedError: sample_weight was not requested")


trait _OptionalRoutedFitPredictor(FitPredictor):
    comptime FitPredictMetadataWeight: AnyType

    def _resolve_fit_predict_weights[W: Copyable & Deinitable](
        self, metadata: Dict[String, W], mut used: Set[String],
        mut keys: List[Optional[String]],
    ) raises -> Bool:
        ...

    def _fit_predict_optional_routed[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], mut index: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.Labels:
        ...


trait _OptionalFitPredictCopyRouter(FitPredictor):
    def _resolve_fit_predict_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool: ...

    def _fit_predict_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Labels: ...


trait _OptionalRoutedTrainingTransformOutput(ConfigurableTransformOutput):
    def _fit_transform_output_optional_routed[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], mut index: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.TransformOutput:
        ...


trait _OptionalRoutedTrainingLabeledOutput(LabeledTransformer):
    def _fit_transform_table_optional_routed[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], mut index: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.LabeledOutput:
        ...


comptime _RoutesOptionalStepRouter[E: BaseEstimator, projection: Bool, terminal_fit: Bool] = (
    (terminal_fit and conforms_to(E, UnsupervisedFitWeightRouter))
    or (projection and not terminal_fit and conforms_to(E, FitTransformProjectionWeightRouter))
    or (not projection and conforms_to(E, FitTransformWeightRouter & UnsupervisedEstimator))
)

comptime _OptionalStepFitWeight[
    E: BaseEstimator, projection: Bool = False, terminal_fit: Bool = False,
] = (
    E.TerminalFitMetadataWeight if terminal_fit and conforms_to(E, _OptionalFitWeightRoutingPipeline)
    else E.ProjectionFitMetadataWeight if projection and conforms_to(E, _OptionalFitWeightRoutingPipeline)
    else E.FitMetadataWeight if conforms_to(E, _OptionalFitWeightRoutingPipeline)
    else E.FitMetadataWeight if _RoutesOptionalStepRouter[E, projection, terminal_fit]
        and conforms_to(E, FitTransformWeightRouter & UnsupervisedEstimator)
    else E.FitTransformWeight if not projection and conforms_to(E, WeightedFitTransformer)
    else E.FitWeight if conforms_to(E, WeightedUnsupervisedEstimator)
        and (projection or conforms_to(E, TransformerMixin))
    else Int
)
comptime _RoutesOptionalFitWeight[
    E: BaseEstimator, projection: Bool = False, terminal_fit: Bool = False,
] = (
    E.RoutesTerminalFitWeight if terminal_fit and conforms_to(E, _OptionalFitWeightRoutingPipeline)
    else E.RoutesProjectionFitWeight if projection and conforms_to(E, _OptionalFitWeightRoutingPipeline)
    else E.RoutesFitTransformWeight if conforms_to(E, _OptionalFitWeightRoutingPipeline)
    else _RoutesOptionalStepRouter[E, projection, terminal_fit] or (
        conforms_to(E, FitMetadataRequestProvider) and (
            (conforms_to(E, WeightedUnsupervisedEstimator) and (projection or conforms_to(E, TransformerMixin)))
            or (not projection and conforms_to(E, WeightedFitTransformer))
        )
    )
)


def _append_optional_step_weight_requests[E: BaseEstimator](
    step: E, mut requests: List[SampleWeightRequest],
):
    comptime if _RoutesOptionalFitWeight[E] and conforms_to(E, _OptionalFitWeightRoutingPipeline):
        step._append_training_weight_requests(requests)
    elif conforms_to(E, FitTransformWeightRouter & UnsupervisedEstimator):
        for request in step.get_fit_weight_requests():
            requests.append(request.copy())
    elif _RoutesOptionalFitWeight[E] and conforms_to(E, FitMetadataRequestProvider):
        requests.append(step.get_metadata_routing())


def _resolve_optional_step_weights[
    E: BaseEstimator, projection: Bool, W: Copyable & Deinitable, terminal_fit: Bool = False,
](
    step: E, metadata: Dict[String, W], mut used: Set[String],
    mut keys: List[Optional[String]],
) raises -> Bool:
    comptime if conforms_to(E, _OptionalFitWeightRoutingPipeline):
        return step._resolve_training_weights[projection, W, terminal_fit](metadata, used, keys)
    elif _RoutesOptionalStepRouter[E, projection, terminal_fit] and conforms_to(
        E, FitTransformWeightRouter & UnsupervisedEstimator
    ):
        var child_keys = List[Optional[String]]()
        var unset = False
        var requested: Optional[String] = None
        for request in step.get_fit_weight_requests():
            if _resolve_fit_weight(request, metadata, used, child_keys):
                unset = True
            var key = child_keys.pop()
            if key:
                requested = key^
        # The router consumes the validated dictionary and takes one slot in the caller's plan.
        comptime if projection and W != E.FitMetadataWeight:
            if requested:
                comptime if terminal_fit:
                    raise Error("TypeError: Pipeline.fit requires matching sample-weight types")
                else:
                    raise Error("TypeError: Pipeline training metadata requires matching sample-weight types")
        keys.append(requested^)
        return unset
    elif _RoutesOptionalFitWeight[E, projection] and conforms_to(E, FitMetadataRequestProvider):
        var unset = _resolve_fit_weight(step.get_metadata_routing(), metadata, used, keys)
        comptime if conforms_to(E, WeightedUnsupervisedEstimator) and (
            projection or not conforms_to(E, WeightedFitTransformer)
        ):
            comptime if W != E.FitWeight:
                if keys[len(keys) - 1]:
                    raise Error("TypeError: Pipeline training metadata requires matching sample-weight types")
        return unset
    else:
        keys.append(None)
        return False


comptime _OptionalStepTransformed[E: UnsupervisedEstimator] = (
    E.Transformed if conforms_to(E, TransformerMixin) else (
        E.Transformed if conforms_to(E, FitTransformer) else NoneType
    )
)


def _fit_optional_routed_step[
    E: UnsupervisedEstimator, T: Copyable & Deinitable, W: Copyable & Deinitable,
](
    mut step: E, X: E.Input, y: Optional[T], metadata: Dict[String, W],
    keys: List[Optional[String]], mut index: Int,
) raises -> _OptionalStepTransformed[E]:
    var copy_index = 0
    return _fit_optional_routed_step(
        step, X, y, metadata, keys, index, List[Optional[Bool]](), copy_index,
    )


def _fit_optional_routed_step[
    E: UnsupervisedEstimator, T: Copyable & Deinitable, W: Copyable & Deinitable,
](
    mut step: E, X: E.Input, y: Optional[T], metadata: Dict[String, W],
    keys: List[Optional[String]], mut index: Int,
    copy_requests: List[Optional[Bool]], mut copy_index: Int,
) raises -> _OptionalStepTransformed[E]:
    comptime if conforms_to(E, _OptionalRoutedFitTransformer):
        comptime if E.Target == T:
            return rebind_var[_OptionalStepTransformed[E]](step._fit_transform_optional_routed(
                X, rebind[Optional[E.Target]](y), metadata, keys, index, copy_requests, copy_index,
            ))
        else:
            var none = Optional[downcast[E.Target, Movable & Deinitable]](None)
            return rebind_var[_OptionalStepTransformed[E]](step._fit_transform_optional_routed(
                X, rebind[Optional[E.Target]](none), metadata, keys, index, copy_requests, copy_index,
            ))
    else:
        var key = keys[index]
        index += 1
        comptime if conforms_to(E, FitTransformWeightRouter):
            comptime assert W == E.FitMetadataWeight, "Pipeline training metadata requires matching sample-weight types"
            if key:
                comptime if E.Target == T:
                    return rebind_var[_OptionalStepTransformed[E]](_fit_transform_weight_router(
                        step, X, rebind[Optional[E.Target]](y), metadata, copy_requests, copy_index,
                    ))
                else:
                    var none = Optional[downcast[E.Target, Movable & Deinitable]](None)
                    return rebind_var[_OptionalStepTransformed[E]](_fit_transform_weight_router(
                        step, X, rebind[Optional[E.Target]](none), metadata, copy_requests, copy_index,
                    ))
        elif _RoutesOptionalFitWeight[E]:
            if key:
                comptime if conforms_to(E, WeightedFitTransformer):
                    comptime assert W == E.FitTransformWeight, "Pipeline training metadata requires matching sample-weight types"
                    return rebind_var[_OptionalStepTransformed[E]](step.fit_transform(
                        X, sample_weight=rebind[E.FitTransformWeight](metadata[key.value()]),
                    ))
                elif conforms_to(E, WeightedUnsupervisedEstimator & TransformerMixin):
                    comptime assert W == E.FitWeight, "Pipeline training metadata requires matching sample-weight types"
                    _ = step.fit(X, sample_weight=rebind[E.FitWeight](metadata[key.value()]))
                    comptime if _RoutesTrainingCopy[E]:
                        if len(copy_requests) > 0:
                            return rebind_var[_OptionalStepTransformed[E]](
                                _project_step_with_copy(step, X, copy_requests, copy_index)
                            )
                    return rebind_var[_OptionalStepTransformed[E]](step.transform(X))
        comptime if conforms_to(E, _TrainingCopyRouter):
            if len(copy_requests) > 0:
                return rebind_var[_OptionalStepTransformed[E]](
                    _fit_transform_with_training_copy(step, X, y, copy_requests, copy_index)
                )
        elif conforms_to(E, TransformerMixin) and _RoutesTrainingCopy[E]:
            if len(copy_requests) > 0:
                return rebind_var[_OptionalStepTransformed[E]](
                    _fit_optional_step_with_copy(step, X, y, copy_requests, copy_index)
                )
        comptime if conforms_to(E, TransformerMixin):
            return rebind_var[_OptionalStepTransformed[E]](_fit_optional_step(step, X, y))
        elif conforms_to(E, FitTransformer) and E.Target == T:
            return rebind_var[_OptionalStepTransformed[E]](step.fit_transform(
                X, rebind[Optional[E.Target]](y),
            ))
        else:
            comptime assert False, "pipeline step must support training transformation"


def _fit_optional_weighted_step[E: UnsupervisedEstimator, W: Copyable & Deinitable](
    mut step: E, X: E.Input, metadata: Dict[String, W], key: Optional[String],
) raises -> Bool:
    comptime if conforms_to(E, WeightedUnsupervisedEstimator & FitMetadataRequestProvider):
        comptime if W == E.FitWeight:
            if key:
                _ = step.fit(X, sample_weight=rebind[E.FitWeight](metadata[key.value()]))
                return True
    return False


def _resolve_inverse_step[Step: InverseTransformer](
    step: Step, metadata: Dict[String, Bool], mut accepted: Set[String],
    mut requests: List[Optional[Bool]],
) raises -> Bool:
    comptime if conforms_to(Step, _InverseCopyRoutingPipeline):
        return step._resolve_inverse_copy(metadata, accepted, requests)
    elif conforms_to(Step, InverseTransformCopyRequestProvider):
        return _resolve_copy_request(
            step.get_inverse_transform_request(), metadata, accepted, requests,
        )
    else:
        return False


def _inverse_step_with_copy[Step: InverseTransformer](
    step: Step, X: Step.Transformed, mut requests: List[Optional[Bool]],
) raises -> Step.Input:
    comptime if conforms_to(Step, _InverseCopyRoutingPipeline):
        check_is_fitted(step)
        return step._inverse_with_copy(X, requests)
    elif conforms_to(Step, InverseTransformCopyRequestProvider):
        var copy = requests.pop()
        if copy:
            return step.inverse_transform(X, copy=copy)
    return step.inverse_transform(X)


comptime _RoutesOptionalPrefixGroups[P: UnsupervisedEstimator, E: UnsupervisedEstimator] = (
    conforms_to(P, _TrainingGroupsRoutingPipeline) and P.Target == E.Target
)


struct TransformerPipeline[
    P: TransformerMixin & UnsupervisedEstimator & Deinitable,
    E: UnsupervisedEstimator & Deinitable,
](
    PipelineEstimator,
    SliceablePipeline,
    _ConfigurablePipelineSteps,
    UnsupervisedEstimator,
    Copyable where conforms_to(P, Copyable) and conforms_to(E, Copyable),
    UnionFeatureNames,
    UnionInputFeatures,
    InputFeatureCount,
    Predictor where conforms_to(E, Predictor),
    _PredictCopyRoutingPipeline where conforms_to(E, Predictor) and (
        _RoutesPrefixProjectionCopy[P] or conforms_to(E, PredictCopyRequestProvider)
        or conforms_to(E, _PredictCopyRoutingPipeline)
    ),
    PredictivePipeline where conforms_to(E, Predictor),
    ProbabilityPredictor where conforms_to(E, ProbabilityPredictor),
    ProbabilityAvailability where conforms_to(E, ProbabilityAvailability),
    LogProbabilityPredictor where conforms_to(E, LogProbabilityPredictor),
    _InferenceCopyRoutingPipeline where _RoutesPrefixProjectionCopy[P]
        or conforms_to(E, _InferenceCopyRoutingPipeline),
    _ProbabilityCopyRoutingPipeline where conforms_to(E, ProbabilityPredictor) and (
        _RoutesPrefixProjectionCopy[P] or conforms_to(E, _ProbabilityCopyRoutingPipeline)
    ),
    _LogProbabilityCopyRoutingPipeline where conforms_to(E, LogProbabilityPredictor) and (
        _RoutesPrefixProjectionCopy[P] or conforms_to(E, _LogProbabilityCopyRoutingPipeline)
    ),
    TransformEstimator where conforms_to(E, TransformerMixin) or conforms_to(E, FitTransformer),
    TransformerMixin where conforms_to(E, TransformerMixin),
    TransformingPipeline where conforms_to(E, TransformerMixin),
    LabeledTransform where conforms_to(E, LabeledTransform),
    LabeledTransformer where conforms_to(E, LabeledTransformer),
    TransformOutputProvider where conforms_to(E, TransformOutputProvider),
    ConfigurableTransformOutput where conforms_to(E, ConfigurableTransformOutput),
    _PipelineOutputConfiguration where _SupportsOutputConfiguration[P] or _SupportsOutputConfiguration[E],
    _OutputProjectionCopyPipeline where _RoutesOutputProjectionCopy[P, E],
    _LabeledProjectionCopyPipeline where _RoutesTableProjectionCopy[P, E],
    _ProjectionCopyPipeline where conforms_to(E, TransformerMixin) and (
        conforms_to(P, TransformCopyRequestProvider) or conforms_to(P, _ProjectionCopyRoutingPipeline)
        or conforms_to(E, TransformCopyRequestProvider) or conforms_to(E, _ProjectionCopyRoutingPipeline)
        or conforms_to(P, MutableTransformCopyRequestProvider) or conforms_to(E, MutableTransformCopyRequestProvider)
    ),
    FitTransformer where conforms_to(E, FitTransformer) or conforms_to(E, TransformerMixin),
    _GroupsRoutingPipeline where (_RoutesOptionalPrefixGroups[P, E] or conforms_to(E, _GroupsRoutingPipeline))
        and conforms_to(E.Target, Copyable & Deinitable) and conforms_to(P.Transformed, Deinitable),
    _OptionalFitGroupsRoutingPipeline where (
        _RoutesOptionalPrefixGroups[P, E] or conforms_to(E, _OptionalFitGroupsRoutingPipeline)
    ) and (
        _RoutesOptionalPrefixGroups[P, E] or conforms_to(E, _GroupsRoutingPipeline)
    ) and conforms_to(E.Target, Copyable & Deinitable) and conforms_to(P.Transformed, Deinitable),
    _TrainingGroupsRoutingPipeline where (conforms_to(E, FitTransformer) or conforms_to(E, TransformerMixin))
        and (_RoutesOptionalPrefixGroups[P, E] or conforms_to(E, _TrainingGroupsRoutingPipeline))
        and (_RoutesOptionalPrefixGroups[P, E] or conforms_to(E, _GroupsRoutingPipeline))
        and conforms_to(E.Target, Copyable & Deinitable) and conforms_to(P.Transformed, Deinitable),
    _LabeledTrainingGroupsRouter where conforms_to(E, LabeledTransformer)
        and (_RoutesOptionalPrefixGroups[P, E] or conforms_to(E, _LabeledTrainingGroupsRouter))
        and (_RoutesOptionalPrefixGroups[P, E] or conforms_to(E, _GroupsRoutingPipeline))
        and conforms_to(E.Target, Copyable & Deinitable) and conforms_to(P.Transformed, Deinitable),
    _OutputTrainingGroupsRouter where conforms_to(E, ConfigurableTransformOutput)
        and (_RoutesOptionalPrefixGroups[P, E] or conforms_to(E, _OutputTrainingGroupsRouter))
        and (_RoutesOptionalPrefixGroups[P, E] or conforms_to(E, _GroupsRoutingPipeline))
        and conforms_to(E.Target, Copyable & Deinitable) and conforms_to(P.Transformed, Deinitable),
    _OptionalFitCopyRouter where _RoutesTrainingCopy[P] or conforms_to(E, _OptionalFitCopyRouter),
    _TrainingProjectionCopyRouter where _RoutesLabeledTrainingCopy[P, E] or _RoutesOutputTrainingCopy[P, E],
    _LabeledTrainingCopyRouter where _RoutesLabeledTrainingCopy[P, E]
        and (_RoutesLabeledTrainingCopy[P, E] or _RoutesOutputTrainingCopy[P, E]),
    _OutputTrainingCopyRouter where _RoutesOutputTrainingCopy[P, E]
        and (_RoutesLabeledTrainingCopy[P, E] or _RoutesOutputTrainingCopy[P, E]),
    _TrainingCopyRouter where (conforms_to(E, FitTransformer) or conforms_to(E, TransformerMixin))
        and (_RoutesTrainingCopy[P] or _RoutesTrainingCopy[E]),
    _OptionalFitWeightRoutingPipeline where (
        _RoutesOptionalFitWeight[P] or _RoutesOptionalFitWeight[E]
        or _RoutesOptionalFitWeight[E, True] or _RoutesOptionalFitWeight[E, True, True]
    ),
    _OptionalRoutedFitTransformer where (conforms_to(E, FitTransformer) or conforms_to(E, TransformerMixin)) and (
        _RoutesOptionalFitWeight[P] or _RoutesOptionalFitWeight[E] or _RoutesOptionalFitWeight[E, True]
    ),
    _OptionalRoutedTrainingLabeledOutput where conforms_to(E, LabeledTransformer) and (
        _RoutesOptionalFitWeight[P] or _RoutesOptionalFitWeight[E] or _RoutesOptionalFitWeight[E, True]
    ),
    _OptionalRoutedTrainingTransformOutput where conforms_to(E, ConfigurableTransformOutput) and (
        _RoutesOptionalFitWeight[P] or _RoutesOptionalFitWeight[E] or _RoutesOptionalFitWeight[E, True]
    ),
    FitPredictor where conforms_to(E, FitPredictor),
    _OptionalRoutedFitPredictor where conforms_to(E, FitPredictor) and (
        _RoutesOptionalFitWeight[P] or conforms_to(E, _OptionalRoutedFitPredictor)
        or conforms_to(E, FitPredictWeightRequestProvider)
    ),
    _OptionalFitPredictCopyRouter where conforms_to(E, FitPredictor) and (
        _RoutesTrainingCopy[P] or conforms_to(E, _OptionalFitPredictCopyRouter)
    ),
    ClusterIdentity where conforms_to(E, ClusterIdentity),
    ClusterMixin where conforms_to(E, ClusterMixin),
    SampleScorer where conforms_to(E, SampleScorer),
    DensityMixin where conforms_to(E, DensityMixin),
    UnsupervisedScorer where conforms_to(E, UnsupervisedScorer),
    _OptionalScoreCopyRoutingPipeline where conforms_to(E, UnsupervisedScorer) and (
        conforms_to(P, TransformCopyRequestProvider)
        or conforms_to(P, MutableTransformCopyRequestProvider)
        or conforms_to(P, _ProjectionCopyRoutingPipeline)
        or conforms_to(E, _OptionalScoreCopyRoutingPipeline)
    ),
    WeightedUnsupervisedScorer where conforms_to(E, WeightedUnsupervisedScorer),
    ScoreMetadataRequestProvider where conforms_to(
        E, WeightedUnsupervisedScorer & ScoreMetadataRequestProvider
    ),
    DecisionFunction where conforms_to(E, DecisionFunction),
    _DecisionCopyRoutingPipeline where conforms_to(E, DecisionFunction) and (
        _RoutesPrefixProjectionCopy[P] or conforms_to(E, _DecisionCopyRoutingPipeline)
    ),
    OutlierMixin where conforms_to(E, OutlierMixin),
    InverseTransformer where conforms_to(P, InverseTransformer) and conforms_to(E, InverseTransformer),
    _InverseCopyRoutingPipeline where conforms_to(P, InverseTransformer) and conforms_to(E, InverseTransformer) and (
        conforms_to(P, InverseTransformCopyRequestProvider) or conforms_to(P, _InverseCopyRoutingPipeline)
        or conforms_to(E, InverseTransformCopyRequestProvider) or conforms_to(E, _InverseCopyRoutingPipeline)
    ),
):
    """An optional-target transformer followed by an unsupervised estimator."""

    comptime Prefix = Self.P
    comptime Final = Self.E
    comptime FitMetadataWeight = (
        _OptionalStepFitWeight[Self.P] if _RoutesOptionalFitWeight[Self.P]
        else _OptionalStepFitWeight[Self.E]
    )
    comptime RoutesFitTransformWeight = (
        _RoutesOptionalFitWeight[Self.P] or _RoutesOptionalFitWeight[Self.E]
    )
    comptime RoutesProjectionFitWeight = (
        _RoutesOptionalFitWeight[Self.P] or _RoutesOptionalFitWeight[Self.E, True]
    )
    comptime ProjectionFitMetadataWeight = (
        _OptionalStepFitWeight[Self.P] if _RoutesOptionalFitWeight[Self.P]
        else _OptionalStepFitWeight[Self.E, True]
    )
    comptime RoutesTerminalFitWeight = (
        _RoutesOptionalFitWeight[Self.P] or _RoutesOptionalFitWeight[Self.E, True, True]
    )
    comptime TerminalFitMetadataWeight = (
        _OptionalStepFitWeight[Self.P] if _RoutesOptionalFitWeight[Self.P]
        else _OptionalStepFitWeight[Self.E, True, True]
    )
    comptime Input = Self.P.Input
    comptime Target = Self.E.Target
    comptime Transformed where conforms_to(Self.E, FitTransformer) or conforms_to(
        Self.E, TransformerMixin
    ) = _OptionalStepTransformed[Self.E]
    comptime Labels where conforms_to(Self.E, FitPredictor) = Self.E.Labels
    comptime FitPredictMetadataWeight = (
        _OptionalStepFitWeight[Self.P] if _RoutesOptionalFitWeight[Self.P]
        else (
            Self.E.FitPredictMetadataWeight if conforms_to(Self.E, _OptionalRoutedFitPredictor)
            else (Self.E.FitPredictWeight if conforms_to(Self.E, FitPredictWeightRequestProvider) else Int)
        )
    )
    comptime LabeledOutput where conforms_to(Self.E, LabeledTransform) = Self.E.LabeledOutput
    comptime TransformOutput where conforms_to(
        Self.E, TransformOutputProvider
    ) = Self.E.TransformOutput
    comptime Prediction where conforms_to(Self.E, Predictor) = Self.E.Prediction
    comptime Probabilities where conforms_to(Self.E, ProbabilityPredictor) = Self.E.Probabilities
    comptime SampleScores where conforms_to(Self.E, SampleScorer) = Self.E.SampleScores
    comptime Decision where conforms_to(Self.E, DecisionFunction) = Self.E.Decision
    comptime ScoreWeight = Self.E.ScoreWeight if conforms_to(Self.E, WeightedUnsupervisedScorer) else NoneType
    comptime Params = PipelineParams[Self.P.Params, Self.E.Params]
    var transformer_name: String
    var estimator_name: String
    var transformer: Self.P
    var estimator: Self.E

    def _step_name(self, index: Int) -> String:
        return self.transformer_name if index == 0 else self.estimator_name

    # Each stored step lives for the supplied immutable borrow of the pipeline.
    def _prefix_step[origin: ImmOrigin](
        ref[origin] self,
    ) -> ref[origin] Self.Prefix:
        return Pointer(to=self.transformer).unsafe_origin_cast[origin]()[]

    def _final_step[origin: ImmOrigin](
        ref[origin] self,
    ) -> ref[origin] Self.Final:
        return Pointer(to=self.estimator).unsafe_origin_cast[origin]()[]

    def flat_steps[origin: ImmOrigin](
        ref[origin] self,
    ) -> FlatPipelineSteps[Self.P, Self.E, origin] where conforms_to(Self.E, PipelineSteps):
        """Borrow the prefix and the two immediate steps of a sequential tail."""
        return FlatPipelineSteps[Self.P, Self.E, origin](
            Pointer(to=self._prefix_step()), Pointer(to=self._final_step()),
            Pointer(to=self.transformer_name).unsafe_origin_cast[origin](),
        )

    def _set_named_step_params[Step: BaseEstimator](
        mut self, name: StringSpan, params: Step.Params,
    ) raises:
        var index = self._step_index(name)
        _set_named_step_params[Step](self.transformer, self.estimator, index, name, params)

    def get_flat_step_params[Step: BaseEstimator](
        self, name: StringSpan, deep: Bool = True,
    ) raises -> Step.Params where conforms_to(Self.E, PipelineSteps):
        """Return the named step's owned parameter record."""
        return self.flat_steps().named_step[Step](name).get_params(deep)

    def set_flat_step_params[origin: MutOrigin, //, Step: BaseEstimator](
        ref[origin] self, name: StringSpan, params: Step.Params,
    ) raises -> ref[self] Self where conforms_to(Self.E, _ConfigurablePipelineSteps):
        """Set one named step's configuration and return the pipeline."""
        _set_flat_step_params[Step](
            self.transformer, self.estimator, self.transformer_name, name, params,
        )
        return self

    def flat_slice[origin: ImmOrigin, //, start: Int = 0, stop: Int = 3, stride: Int = 1](
        ref[origin] self,
    ) -> FlatPipelineSlice[Self, Self.P, Self.E, origin, start, stop, stride] where conforms_to(Self.E, PipelineSteps):
        """Borrow a half-open range across the prefix and the two steps of its tail."""
        return FlatPipelineSlice[Self, Self.P, Self.E, origin, start, stop, stride](Pointer(to=self))

    def __init__(
        out self, var transformer: Self.P, var estimator: Self.E,
        *, transformer_name: String = "transformer", estimator_name: String = "estimator",
    ) raises:
        comptime assert Self.P.Transformed == Self.E.Input, "pipeline intermediate types must match"
        self.transformer_name = transformer_name
        self.estimator_name = estimator_name
        self.transformer = transformer^
        self.estimator = estimator^
        self._validate_names()

    def _validate_names(self) raises:
        _validate_pipeline_names(self.transformer_name, self.estimator_name)

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.transformer_name, self.estimator_name,
                           self.transformer.get_params(deep), self.estimator.get_params(deep))

    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _validate_pipeline_names(params.transformer_name, params.estimator_name)
        self.transformer_name = params.transformer_name
        self.estimator_name = params.estimator_name
        _ = self.transformer.set_params(params.transformer)
        _ = self.estimator.set_params(params.estimator)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(clone(self.transformer), clone(self.estimator),
                    transformer_name=self.transformer_name, estimator_name=self.estimator_name)

    def __sklearn_is_fitted__(self) -> Bool:
        comptime if conforms_to(Self.E, _PassthroughStep):
            return self.transformer.__sklearn_is_fitted__()
        else:
            return self.estimator.__sklearn_is_fitted__()

    def n_features_in_(self) raises -> Int:
        """Delegate to the first step without duplicating its learned state."""
        return _pipeline_input_features(self.transformer, self.transformer_name)

    def get_n_features_in(self) raises -> Int:
        return self.n_features_in_()

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self._validate_names()
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _fit_optional_step(self.transformer, X, y)
            _ = self.estimator.fit(rebind[Self.E.Input](transformed), y)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        y: Optional[Self.Target] = None,
        *,
        metadata: Dict[String, Self.TerminalFitMetadataWeight],
    ) raises -> ref[self] Self where conforms_to(
        Self, _OptionalFitWeightRoutingPipeline
    ) and Self.RoutesTerminalFitWeight and conforms_to(
        Self.TerminalFitMetadataWeight, Copyable & Deinitable
    ):
        """Fit with sample weights requested by the prefixes and terminal fit."""
        if len(metadata) == 0:
            return self.fit(X, y)
        var keys = self._training_weight_keys[True, Self.TerminalFitMetadataWeight, terminal_fit=True](
            metadata, "fit",
        )
        var index = 0
        var copy_index = 0
        self._fit_optional_routed(X, y, metadata, keys, index, List[Optional[Bool]](), copy_index)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.TerminalFitMetadataWeight],
        copy_metadata: Dict[String, Bool],
    ) raises -> ref[self] Self where conforms_to(
        Self, _OptionalFitWeightRoutingPipeline & _OptionalFitCopyRouter
    ) and Self.RoutesTerminalFitWeight and conforms_to(
        Self.TerminalFitMetadataWeight, Copyable & Deinitable
    ):
        """Route weights and training copy requests in the same call."""
        if len(metadata) == 0:
            return self.fit(X, y, metadata=copy_metadata)
        if len(copy_metadata) == 0:
            return self.fit(X, y, metadata=metadata)
        var keys = self._training_weight_keys[True, Self.TerminalFitMetadataWeight, terminal_fit=True](
            metadata, "fit",
        )
        var requests = self._fit_copy_requests(copy_metadata, "fit")
        var index = 0
        var copy_index = 0
        self._fit_optional_routed(X, y, metadata, keys, index, requests, copy_index)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        y: Optional[Self.Target] = None,
        *,
        metadata: Dict[String, Bool],
    ) raises -> ref[self] Self where conforms_to(Self, _OptionalFitCopyRouter):
        """Route copy requests to the transforms used during fitting."""
        if len(metadata) == 0:
            return self.fit(X, y)
        var requests = self._fit_copy_requests(metadata, "fit")
        var index = 0
        self._fit_with_copy(X, y, requests, index)
        return self

    def _fit_copy_requests(
        self, metadata: Dict[String, Bool], method: String,
    ) raises -> List[Optional[Bool]]:
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_fit_copy(metadata, accepted, requests)
        _validate_copy_metadata(method, len(metadata), len(accepted), unset)
        return requests^

    def _resolve_fit_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        self._validate_names()
        var prefix_unset = _resolve_training_step_copy(self.transformer, metadata, accepted, requests)
        comptime if conforms_to(Self.E, _OptionalFitCopyRouter):
            var final_unset = self.estimator._resolve_fit_copy(metadata, accepted, requests)
            return prefix_unset or final_unset
        return prefix_unset

    def _fit_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises where conforms_to(Self, _OptionalFitCopyRouter):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _fit_optional_step_with_copy(self.transformer, X, y, requests, index)
            ref final_input = rebind[Self.E.Input](transformed)
            comptime if conforms_to(Self.E, _OptionalFitCopyRouter):
                self.estimator._fit_with_copy(final_input, y, requests, index)
            else:
                _ = self.estimator.fit(final_input, y)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _fit_optional_routed[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], mut index: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises where conforms_to(Self, _OptionalFitWeightRoutingPipeline):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = _fit_optional_routed_step(
                self.transformer, X, y, metadata, keys, index, copy_requests, copy_index,
            )
            self._fit_optional_routed_final(
                rebind[Self.E.Input](transformed), y, metadata, keys, index, copy_requests, copy_index,
            )
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _fit_optional_routed_final[W: Copyable & Deinitable](
        mut self, X: Self.E.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], mut index: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises:
        comptime if conforms_to(Self.E, _OptionalFitWeightRoutingPipeline):
            self.estimator._fit_optional_routed(X, y, metadata, keys, index, copy_requests, copy_index)
        elif conforms_to(Self.E, _OptionalFitCopyRouter):
            if len(copy_requests) > 0:
                self.estimator._fit_with_copy(X, y, copy_requests, copy_index)
            else:
                _ = self.estimator.fit(X, y)
        elif conforms_to(Self.E, UnsupervisedFitWeightRouter):
            comptime if W == Self.E.FitMetadataWeight:
                if keys[index]:
                    self.estimator.fit_with_routed_weights(X, rebind[Optional[Self.E.Target]](y), metadata)
                    return
            _ = self.estimator.fit(X, y)
        else:
            if not _fit_optional_weighted_step(self.estimator, X, metadata, keys[index]):
                _ = self.estimator.fit(X, y)

    def fit_predict(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.Labels where conforms_to(Self.E, FitPredictor):
        self._validate_names()
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _fit_optional_step(self.transformer, X, y)
            return self.estimator.fit_predict(rebind[Self.E.Input](transformed), y)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit_predict(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitPredictMetadataWeight],
    ) raises -> Self.Labels where conforms_to(Self, _OptionalRoutedFitPredictor) and conforms_to(
        Self.FitPredictMetadataWeight, Copyable & Deinitable
    ):
        """Route sample weights to training prefixes and the terminal fit_predict."""
        if len(metadata) == 0:
            return self.fit_predict(X, y)
        var keys = self._fit_predict_weight_keys(metadata)
        var index = 0
        var copy_index = 0
        return self._fit_predict_optional_routed(
            X, y, metadata, keys, index, List[Optional[Bool]](), copy_index,
        )

    def fit_predict(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitPredictMetadataWeight],
        copy_metadata: Dict[String, Bool],
    ) raises -> Self.Labels where conforms_to(
        Self, _OptionalRoutedFitPredictor & _OptionalFitPredictCopyRouter
    ) and conforms_to(Self.FitPredictMetadataWeight, Copyable & Deinitable):
        """Route weights and training copy requests in the same call."""
        if len(metadata) == 0:
            return self.fit_predict(X, y, metadata=copy_metadata)
        if len(copy_metadata) == 0:
            return self.fit_predict(X, y, metadata=metadata)
        var keys = self._fit_predict_weight_keys(metadata)
        var requests = self._fit_predict_copy_requests(copy_metadata)
        var index = 0
        var copy_index = 0
        return self._fit_predict_optional_routed(X, y, metadata, keys, index, requests, copy_index)

    def _fit_predict_weight_keys[W: Copyable & Deinitable](
        self, metadata: Dict[String, W],
    ) raises -> List[Optional[String]] where conforms_to(Self, _OptionalRoutedFitPredictor):
        var used = Set[String]()
        var keys = List[Optional[String]]()
        var unset = self._resolve_fit_predict_weights(metadata, used, keys)
        _validate_training_weight_keys("fit_predict", len(metadata), len(used), unset)
        return keys^

    def fit_predict(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Bool],
    ) raises -> Self.Labels where conforms_to(Self, _OptionalFitPredictCopyRouter):
        """Route copy requests to the transforms that produce training features."""
        if len(metadata) == 0:
            return self.fit_predict(X, y)
        var requests = self._fit_predict_copy_requests(metadata)
        var index = 0
        return self._fit_predict_with_copy(X, y, requests, index)

    def _fit_predict_copy_requests(
        self, metadata: Dict[String, Bool],
    ) raises -> List[Optional[Bool]] where conforms_to(Self, _OptionalFitPredictCopyRouter):
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_fit_predict_copy(metadata, accepted, requests)
        _validate_copy_metadata("fit_predict", len(metadata), len(accepted), unset)
        return requests^

    def _resolve_fit_predict_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _OptionalFitPredictCopyRouter):
        self._validate_names()
        var prefix_unset = _resolve_training_step_copy(self.transformer, metadata, accepted, requests)
        comptime if conforms_to(Self.E, _OptionalFitPredictCopyRouter):
            var final_unset = self.estimator._resolve_fit_predict_copy(metadata, accepted, requests)
            return prefix_unset or final_unset
        return prefix_unset

    def _fit_predict_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Labels where conforms_to(Self, _OptionalFitPredictCopyRouter):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = _fit_optional_step_with_copy(self.transformer, X, y, requests, index)
            ref final_input = rebind[Self.E.Input](transformed)
            comptime if conforms_to(Self.E, _OptionalFitPredictCopyRouter):
                return self.estimator._fit_predict_with_copy(final_input, y, requests, index)
            else:
                return self.estimator.fit_predict(final_input, y)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _resolve_fit_predict_weights[W: Copyable & Deinitable](
        self, metadata: Dict[String, W], mut used: Set[String],
        mut keys: List[Optional[String]],
    ) raises -> Bool where conforms_to(Self, _OptionalRoutedFitPredictor):
        self._validate_names()
        var prefix_unset = _resolve_optional_step_weights[Self.P, False, W](
            self.transformer, metadata, used, keys,
        )
        comptime if conforms_to(Self.E, _OptionalRoutedFitPredictor):
            var final_unset = self.estimator._resolve_fit_predict_weights(metadata, used, keys)
            return prefix_unset or final_unset
        elif conforms_to(Self.E, FitPredictWeightRequestProvider):
            var final_unset = _resolve_fit_weight(self.estimator.get_metadata_routing(), metadata, used, keys)
            comptime if W != Self.E.FitPredictWeight:
                if keys[len(keys) - 1]:
                    raise Error("TypeError: Pipeline.fit_predict requires matching sample-weight types")
            return prefix_unset or final_unset
        return prefix_unset

    def _fit_predict_optional_routed[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], mut index: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.Labels where conforms_to(Self, _OptionalRoutedFitPredictor):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _fit_optional_routed_step(
                self.transformer, X, y, metadata, keys, index, copy_requests, copy_index,
            )
            ref final_input = rebind[Self.E.Input](transformed)
            comptime if conforms_to(Self.E, _OptionalRoutedFitPredictor):
                return self.estimator._fit_predict_optional_routed(
                    final_input, y, metadata, keys, index, copy_requests, copy_index,
                )
            elif conforms_to(Self.E, _OptionalFitPredictCopyRouter):
                if len(copy_requests) > 0:
                    return self.estimator._fit_predict_with_copy(final_input, y, copy_requests, copy_index)
            elif conforms_to(Self.E, FitPredictWeightRequestProvider):
                comptime if W == Self.E.FitPredictWeight:
                    var key = keys[index]
                    if key:
                        return self.estimator.fit_predict(
                            final_input, y, sample_weight=rebind[Self.E.FitPredictWeight](metadata[key.value()]),
                        )
            return self.estimator.fit_predict(final_input, y)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _resolve_fit_groups[training: Bool, G: Copyable & Deinitable](
        self, metadata: Dict[String, G], mut accepted: Set[String],
    ) raises -> Bool where conforms_to(Self, _GroupsRoutingPipeline):
        self._validate_names()
        var unset = False
        comptime if _RoutesOptionalPrefixGroups[Self.P, Self.E]:
            unset = self.transformer._resolve_fit_groups[True](metadata, accepted)
        comptime if conforms_to(Self.E, _GroupsRoutingPipeline):
            var final_unset = self.estimator._resolve_fit_groups[training](metadata, accepted)
            return unset or final_unset
        return unset

    def _fit_optional_prefix_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, G],
    ) raises -> Self.P.Transformed where conforms_to(Self.Target, Copyable & Deinitable):
        comptime if _RoutesOptionalPrefixGroups[Self.P, Self.E]:
            return self.transformer._fit_transform_with_groups(
                X, rebind[Optional[Self.P.Target]](y), metadata,
            )
        return _fit_optional_step(self.transformer, X, y)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, G: Copyable & Deinitable](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
        *, groups_metadata: Dict[String, G],
    ) raises -> ref[self] Self where conforms_to(Self, _OptionalFitGroupsRoutingPipeline):
        """Route groups through prefix training transforms and the terminal fit."""
        _validate_pipeline_groups[False](self, groups_metadata, "fit")
        self._fit_with_groups(X, y, groups_metadata)
        return self

    def _fit_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, G],
    ) raises where conforms_to(Self, _OptionalFitGroupsRoutingPipeline):
        var transformed = self._fit_optional_prefix_with_groups(X, y, metadata)
        ref final_input = rebind[Self.E.Input](transformed)
        comptime if conforms_to(Self.E, _OptionalFitGroupsRoutingPipeline):
            self.estimator._fit_with_groups(final_input, y, metadata)
        else:
            _ = self.estimator.fit(final_input, y)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, G: Copyable & Deinitable](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
        *, groups_metadata: Dict[String, G], metadata: Dict[String, Self.TerminalFitMetadataWeight],
        copy_metadata: Dict[String, Bool] = Dict[String, Bool](),
    ) raises -> ref[self] Self where conforms_to(Self, _OptionalFitGroupsRoutingPipeline)
        and conforms_to(Self.P, _TrainingGroupsWeightRouter)
        and not conforms_to(Self.P, _OptionalFitWeightRoutingPipeline)
        and not conforms_to(Self.E, _GroupsRoutingPipeline)
        and _RoutesOptionalPrefixGroups[Self.P, Self.E]
        and conforms_to(Self.TerminalFitMetadataWeight, Copyable & Deinitable):
        """Fit a grouped and weighted training prefix before the terminal fit."""
        _validate_pipeline_groups[False](self, groups_metadata, "fit")
        var keys = self._training_weight_keys[True, Self.TerminalFitMetadataWeight, terminal_fit=True](
            metadata, "fit",
        )
        var requests = List[Optional[Bool]]()
        if len(copy_metadata) > 0:
            requests = self._fit_copy_requests(copy_metadata, "fit")
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var copy_index = 0
            var transformed = self.transformer._fit_transform_with_routed_groups_and_weights(
                X, rebind[Optional[Self.P.Target]](y), groups_metadata, metadata, requests, copy_index,
            )
            # The prefix consumes its dictionary directly and occupies one weight slot.
            var index = 1
            self._fit_optional_routed_final(
                rebind[Self.E.Input](transformed), y, metadata, keys, index, requests, copy_index,
            )
        else:
            comptime assert False, "pipeline needs destructible intermediate values"
        return self

    def fit_transform[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, groups_metadata: Dict[String, G],
    ) raises -> Self.Transformed where conforms_to(Self, _TrainingGroupsRoutingPipeline):
        """Route row groups to the requesting training transforms."""
        _validate_pipeline_groups[True](self, groups_metadata, "fit_transform")
        return self._fit_transform_with_groups(X, y, groups_metadata)

    def _fit_transform_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, G],
    ) raises -> Self.Transformed where conforms_to(Self, _TrainingGroupsRoutingPipeline):
        var transformed = self._fit_optional_prefix_with_groups(X, y, metadata)
        ref final_input = rebind[Self.E.Input](transformed)
        comptime if conforms_to(Self.E, _TrainingGroupsRoutingPipeline):
            return rebind_var[Self.Transformed](self.estimator._fit_transform_with_groups(
                final_input, rebind[Optional[Self.E.Target]](y), metadata,
            ))
        elif conforms_to(Self.E, _PassthroughStep):
            return rebind_var[Self.Transformed](transformed^)
        elif conforms_to(Self.E, TransformerMixin):
            return rebind_var[Self.Transformed](_fit_optional_transform(self.estimator, final_input, y))
        elif conforms_to(Self.E, FitTransformer):
            return rebind_var[Self.Transformed](self.estimator.fit_transform(
                final_input, rebind[Optional[Self.E.Target]](y),
            ))
        else:
            comptime assert False, "pipeline final step must support fit_transform or transform"

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed where conforms_to(Self.E, FitTransformer) or conforms_to(
        Self.E, TransformerMixin
    ):
        self._validate_names()
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _fit_optional_step(self.transformer, X, y)
            comptime if conforms_to(Self.E, _PassthroughStep):
                return rebind_var[Self.Transformed](transformed^)
            elif conforms_to(Self.E, TransformerMixin):
                return rebind_var[Self.Transformed](_fit_optional_transform(
                    self.estimator, rebind[Self.E.Input](transformed), y,
                ))
            elif conforms_to(Self.E, FitTransformer):
                return rebind_var[Self.Transformed](self.estimator.fit_transform(
                    rebind[Self.E.Input](transformed), rebind[Optional[Self.E.Target]](y),
                ))
            else:
                comptime assert False, "pipeline final step must support fit_transform or transform"
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.Transformed where conforms_to(
        Self, _OptionalRoutedFitTransformer
    ) and Self.RoutesFitTransformWeight and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Fit and transform with requested sample weights."""
        if len(metadata) == 0:
            return self.fit_transform(X, y)
        var keys = self._training_weight_keys[False, Self.FitMetadataWeight](metadata, "fit_transform")
        var index = 0
        var copy_index = 0
        return self._fit_transform_optional_routed(X, y, metadata, keys, index, List[Optional[Bool]](), copy_index)

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight], copy_metadata: Dict[String, Bool],
    ) raises -> Self.Transformed where conforms_to(
        Self, _OptionalRoutedFitTransformer & _TrainingCopyRouter
    ) and Self.RoutesFitTransformWeight and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Route sample weights and copy requests in one training projection."""
        if len(metadata) == 0:
            return self.fit_transform(X, y, metadata=copy_metadata)
        if len(copy_metadata) == 0:
            return self.fit_transform(X, y, metadata=metadata)
        var keys = self._training_weight_keys[False, Self.FitMetadataWeight](metadata, "fit_transform")
        var requests = self._training_copy_requests(copy_metadata)
        var index = 0
        var copy_index = 0
        return self._fit_transform_optional_routed(X, y, metadata, keys, index, requests, copy_index)

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Bool],
    ) raises -> Self.Transformed where conforms_to(Self, _TrainingCopyRouter):
        """Route copy requests to the transforms that produce training features."""
        if len(metadata) == 0:
            return self.fit_transform(X, y)
        var requests = self._training_copy_requests(metadata)
        var index = 0
        return self._fit_transform_with_copy(X, y, requests, index)

    def _resolve_training_projection_copy[labeled: Bool](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        self._validate_names()
        var prefix_unset = _resolve_training_step_copy(self.transformer, metadata, accepted, requests)
        var final_unset = _resolve_terminal_training_projection_copy[labeled](
            self.estimator, metadata, accepted, requests,
        )
        return prefix_unset or final_unset

    def _training_copy_requests(
        self, metadata: Dict[String, Bool],
    ) raises -> List[Optional[Bool]] where conforms_to(Self, _TrainingCopyRouter):
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_training_copy(metadata, accepted, requests)
        _validate_copy_metadata("fit_transform", len(metadata), len(accepted), unset)
        return requests^

    def _resolve_training_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _TrainingCopyRouter):
        self._validate_names()
        var prefix_unset = _resolve_training_step_copy(self.transformer, metadata, accepted, requests)
        var final_unset = _resolve_training_step_copy(self.estimator, metadata, accepted, requests)
        return prefix_unset or final_unset

    def _fit_transform_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed where conforms_to(Self, _TrainingCopyRouter):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _fit_optional_step_with_copy(self.transformer, X, y, requests, index)
            comptime if conforms_to(Self.E, _PassthroughStep):
                return rebind_var[Self.Transformed](transformed^)
            elif conforms_to(Self.E, _TrainingCopyRouter):
                return rebind_var[Self.Transformed](self.estimator._fit_transform_with_copy(
                    rebind[Self.E.Input](transformed), rebind[Optional[Self.E.Target]](y),
                    requests, index,
                ))
            elif conforms_to(Self.E, TransformerMixin):
                return rebind_var[Self.Transformed](
                    _fit_optional_step_with_copy(
                        self.estimator, rebind[Self.E.Input](transformed), y, requests, index,
                    )
                )
            elif conforms_to(Self.E, FitTransformer):
                return rebind_var[Self.Transformed](
                    self.estimator.fit_transform(
                        rebind[Self.E.Input](transformed), rebind[Optional[Self.E.Target]](y),
                    )
                )
            else:
                comptime assert False, "pipeline final step must support fit_transform or transform"
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def _training_weight_keys[projection: Bool, W: Copyable & Deinitable, terminal_fit: Bool = False](
        self, metadata: Dict[String, W], method: String,
    ) raises -> List[Optional[String]]:
        var used = Set[String]()
        # Keep one slot per leaf, in the order the training calls visit them.
        var keys = List[Optional[String]]()
        var unset = self._resolve_training_weights[projection, W, terminal_fit](metadata, used, keys)
        _validate_training_weight_keys(method, len(metadata), len(used), unset)
        return keys^

    def _append_training_weight_requests(self, mut requests: List[SampleWeightRequest]):
        _append_optional_step_weight_requests(self.transformer, requests)
        _append_optional_step_weight_requests(self.estimator, requests)

    def _resolve_training_weights[projection: Bool, W: Copyable & Deinitable, terminal_fit: Bool = False](
        self, metadata: Dict[String, W], mut used: Set[String],
        mut keys: List[Optional[String]],
    ) raises -> Bool:
        self._validate_names()
        var prefix_unset = _resolve_optional_step_weights[Self.P, False, W](
            self.transformer, metadata, used, keys,
        )
        var final_unset = _resolve_optional_step_weights[Self.E, projection, W, terminal_fit](
            self.estimator, metadata, used, keys,
        )
        return prefix_unset or final_unset

    def _fit_transform_optional_routed[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], mut index: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.Transformed where conforms_to(Self, _OptionalRoutedFitTransformer):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _fit_optional_routed_step(
                self.transformer, X, y, metadata, keys, index, copy_requests, copy_index,
            )
            comptime if conforms_to(Self.E, _PassthroughStep):
                index += 1
                return rebind_var[Self.Transformed](transformed^)
            else:
                return rebind_var[Self.Transformed](_fit_optional_routed_step(
                    self.estimator, rebind[Self.E.Input](transformed), y, metadata, keys, index, copy_requests, copy_index,
                ))
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self where (
        _SupportsOutputConfiguration[Self.P] or _SupportsOutputConfiguration[Self.E]
    ):
        """Configure the public transform container of each supporting step."""
        _set_step_output(self.transformer, transform)
        _set_step_output(self.estimator, transform)
        return self

    def transform_output(
        self, X: Self.Input,
    ) raises -> Self.TransformOutput where conforms_to(Self.E, TransformOutputProvider):
        """Transform the prefix and return the selected final output."""
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return self.estimator.transform_output(rebind[Self.E.Input](transformed))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def transform_output(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputProjectionCopyRoutingPipeline):
        """Route copy requests and return the selected final output."""
        if len(metadata) == 0:
            return self.transform_output(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_output_projection_copy(metadata, accepted, requests)
        _validate_copy_metadata("transform_output", len(metadata), len(accepted), unset)
        var index = 0
        return self._project_output_with_copy(X, requests, index)

    def transform_output_inplace(
        self, mut X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputProjectionCopyRoutingPipeline):
        """Return the selected output, allowing a requesting first step to mutate X."""
        if len(metadata) == 0:
            return self.transform_output(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_output_projection_copy[True](metadata, accepted, requests)
        _validate_copy_metadata("transform_output_inplace", len(metadata), len(accepted), unset)
        var index = 0
        return self._project_output_mutable_with_copy(X, requests, index)

    def _resolve_output_projection_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _OutputProjectionCopyRoutingPipeline):
        var prefix_unset = _resolve_projection_step[mutable_input](
            self.transformer, metadata, accepted, requests,
        )
        var final_unset = _resolve_output_projection_step(
            self.estimator, metadata, accepted, requests,
        )
        return prefix_unset or final_unset

    def _project_output_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputProjectionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return _project_output_step_with_copy(
                self.estimator, rebind[Self.E.Input](transformed), requests, index,
            )
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _project_output_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputProjectionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return _project_output_step_with_copy(
                self.estimator, rebind[Self.E.Input](transformed), requests, index,
            )
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def fit_transform_output[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, groups_metadata: Dict[String, G],
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputTrainingGroupsRouter):
        """Route row groups before producing the configured training output."""
        _validate_pipeline_groups[True](self, groups_metadata, "fit_transform_output")
        return self._fit_transform_output_with_groups(X, y, groups_metadata)

    def _fit_transform_output_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, G],
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputTrainingGroupsRouter):
        var transformed = self._fit_optional_prefix_with_groups(X, y, metadata)
        ref final_input = rebind[Self.E.Input](transformed)
        comptime if conforms_to(Self.E, _OutputTrainingGroupsRouter):
            return self.estimator._fit_transform_output_with_groups(
                final_input, rebind[Optional[Self.E.Target]](y), metadata,
            )
        else:
            return self.estimator.fit_transform_output(final_input, rebind[Optional[Self.E.Target]](y))

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput where conforms_to(Self.E, ConfigurableTransformOutput):
        """Fit the prefix and return the selected final training output."""
        self._validate_names()
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _fit_optional_step(self.transformer, X, y)
            return self.estimator.fit_transform_output(
                rebind[Self.E.Input](transformed), rebind[Optional[Self.E.Target]](y),
            )
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Bool],
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputTrainingCopyRouter):
        """Route copy requests to the transforms used during training."""
        if len(metadata) == 0:
            return self.fit_transform_output(X, y)
        var requests = _training_projection_copy_requests[False](self, metadata, "fit_transform_output")
        var index = 0
        return self._fit_transform_output_with_copy(X, y, requests, index)

    def _fit_transform_output_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.TransformOutput where conforms_to(Self, _OutputTrainingCopyRouter):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = _fit_optional_step_with_copy(self.transformer, X, y, requests, index)
            ref final_input = rebind[Self.E.Input](transformed)
            ref final_target = rebind[Optional[Self.E.Target]](y)
            comptime if conforms_to(Self.E, _OutputTrainingCopyRouter):
                return self.estimator._fit_transform_output_with_copy(
                    final_input, final_target, requests, index,
                )
            else:
                return self.estimator.fit_transform_output(final_input, final_target)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.ProjectionFitMetadataWeight],
    ) raises -> Self.TransformOutput where conforms_to(
        Self, _OptionalRoutedTrainingTransformOutput
    ) and Self.RoutesProjectionFitWeight and conforms_to(
        Self.ProjectionFitMetadataWeight, Copyable & Deinitable
    ):
        """Fit with requested sample weights and return the terminal projection."""
        if len(metadata) == 0:
            return self.fit_transform_output(X, y)
        var keys = self._training_weight_keys[True, Self.ProjectionFitMetadataWeight](metadata, "fit_transform_output")
        var index = 0
        var copy_index = 0
        return self._fit_transform_output_optional_routed(
            X, y, metadata, keys, index, List[Optional[Bool]](), copy_index,
        )

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.ProjectionFitMetadataWeight],
        copy_metadata: Dict[String, Bool],
    ) raises -> Self.TransformOutput where conforms_to(
        Self, _OptionalRoutedTrainingTransformOutput & _OutputTrainingCopyRouter
    ) and Self.RoutesProjectionFitWeight and conforms_to(
        Self.ProjectionFitMetadataWeight, Copyable & Deinitable
    ):
        """Route fit weights and training copy requests in one projection."""
        if len(metadata) == 0:
            return self.fit_transform_output(X, y, metadata=copy_metadata)
        if len(copy_metadata) == 0:
            return self.fit_transform_output(X, y, metadata=metadata)
        var keys = self._training_weight_keys[True, Self.ProjectionFitMetadataWeight](
            metadata, "fit_transform_output",
        )
        var requests = _training_projection_copy_requests[False](self, copy_metadata, "fit_transform_output")
        var index = 0
        var copy_index = 0
        return self._fit_transform_output_optional_routed(X, y, metadata, keys, index, requests, copy_index)

    def _fit_transform_output_optional_routed[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], mut index: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.TransformOutput where conforms_to(Self, _OptionalRoutedTrainingTransformOutput):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = _fit_optional_routed_step(
                self.transformer, X, y, metadata, keys, index, copy_requests, copy_index,
            )
            ref final_input = rebind[Self.E.Input](transformed)
            comptime if conforms_to(Self.E, _OptionalRoutedTrainingTransformOutput):
                return rebind_var[Self.TransformOutput](self.estimator._fit_transform_output_optional_routed(
                    final_input, rebind[Optional[Self.E.Target]](y), metadata, keys, index, copy_requests, copy_index,
                ))
            else:
                comptime if conforms_to(Self.E, FitTransformProjectionWeightRouter):
                    comptime if W == Self.E.FitMetadataWeight:
                        if keys[index]:
                            comptime if conforms_to(Self.E, _TrainingProjectionCopyWeightRouter):
                                if len(copy_requests) > 0:
                                    return self.estimator._fit_transform_output_with_copy_and_weights(
                                        final_input, rebind[Optional[Self.E.Target]](y), metadata,
                                        copy_requests, copy_index,
                                    )
                            return self.estimator.fit_transform_output_with_routed_weights(
                                final_input, rebind[Optional[Self.E.Target]](y), metadata,
                            )
                if _fit_optional_weighted_step(self.estimator, final_input, metadata, keys[index]):
                    return self.estimator.transform_output(final_input)
                comptime if conforms_to(Self.E, _OutputTrainingCopyRouter):
                    if len(copy_requests) > 0:
                        return self.estimator._fit_transform_output_with_copy(
                            final_input, rebind[Optional[Self.E.Target]](y), copy_requests, copy_index,
                        )
                return self.estimator.fit_transform_output(final_input, rebind[Optional[Self.E.Target]](y))
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def transform_table(
        self, X: Self.Input,
    ) raises -> Self.LabeledOutput where conforms_to(Self.E, LabeledTransform):
        """Transform the prefix and let the final step label its output."""
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return self.estimator.transform_table(rebind[Self.E.Input](transformed))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def transform_table(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledProjectionCopyRoutingPipeline):
        """Route transform copy arguments through the labeled projection chain."""
        if len(metadata) == 0:
            return self.transform_table(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_labeled_projection_copy(metadata, accepted, requests)
        _validate_copy_metadata("transform_table", len(metadata), len(accepted), unset)
        var index = 0
        return self._project_table_with_copy(X, requests, index)

    def transform_table_inplace(
        self, mut X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledProjectionCopyRoutingPipeline):
        """Return the labeled output, allowing a requesting first step to mutate X."""
        if len(metadata) == 0:
            return self.transform_table(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_labeled_projection_copy[True](metadata, accepted, requests)
        _validate_copy_metadata("transform_table_inplace", len(metadata), len(accepted), unset)
        var index = 0
        return self._project_mutable_table_with_copy(X, requests, index)

    def _resolve_labeled_projection_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _LabeledProjectionCopyRoutingPipeline):
        var prefix_unset = _resolve_projection_step[mutable_input](
            self.transformer, metadata, accepted, requests,
        )
        var final_unset = _resolve_labeled_projection_step(
            self.estimator, metadata, accepted, requests,
        )
        return prefix_unset or final_unset

    def _project_table_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledProjectionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return _project_table_step_with_copy(
                self.estimator, rebind[Self.E.Input](transformed), requests, index,
            )
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _project_mutable_table_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledProjectionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return _project_table_step_with_copy(
                self.estimator, rebind[Self.E.Input](transformed), requests, index,
            )
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def fit_transform_table[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, groups_metadata: Dict[String, G],
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledTrainingGroupsRouter):
        """Route row groups before producing the labeled training output."""
        _validate_pipeline_groups[True](self, groups_metadata, "fit_transform_table")
        return self._fit_transform_table_with_groups(X, y, groups_metadata)

    def _fit_transform_table_with_groups[G: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, G],
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledTrainingGroupsRouter):
        var transformed = self._fit_optional_prefix_with_groups(X, y, metadata)
        ref final_input = rebind[Self.E.Input](transformed)
        comptime if conforms_to(Self.E, _LabeledTrainingGroupsRouter):
            return self.estimator._fit_transform_table_with_groups(
                final_input, rebind[Optional[Self.E.Target]](y), metadata,
            )
        else:
            return self.estimator.fit_transform_table(final_input, rebind[Optional[Self.E.Target]](y))

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput where conforms_to(Self.E, LabeledTransformer):
        """Fit the prefix and let the final step label its training output."""
        self._validate_names()
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _fit_optional_step(self.transformer, X, y)
            return self.estimator.fit_transform_table(
                rebind[Self.E.Input](transformed), rebind[Optional[Self.E.Target]](y),
            )
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Bool],
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledTrainingCopyRouter):
        """Route copy requests to the transforms used during training."""
        if len(metadata) == 0:
            return self.fit_transform_table(X, y)
        var requests = _training_projection_copy_requests[True](self, metadata, "fit_transform_table")
        var index = 0
        return self._fit_transform_table_with_copy(X, y, requests, index)

    def _fit_transform_table_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.LabeledOutput where conforms_to(Self, _LabeledTrainingCopyRouter):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = _fit_optional_step_with_copy(self.transformer, X, y, requests, index)
            ref final_input = rebind[Self.E.Input](transformed)
            ref final_target = rebind[Optional[Self.E.Target]](y)
            comptime if conforms_to(Self.E, _LabeledTrainingCopyRouter):
                return self.estimator._fit_transform_table_with_copy(
                    final_input, final_target, requests, index,
                )
            else:
                return self.estimator.fit_transform_table(final_input, final_target)
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.ProjectionFitMetadataWeight],
    ) raises -> Self.LabeledOutput where conforms_to(
        Self, _OptionalRoutedTrainingLabeledOutput
    ) and Self.RoutesProjectionFitWeight and conforms_to(
        Self.ProjectionFitMetadataWeight, Copyable & Deinitable
    ):
        """Fit with requested sample weights and return the terminal projection."""
        if len(metadata) == 0:
            return self.fit_transform_table(X, y)
        var keys = self._training_weight_keys[True, Self.ProjectionFitMetadataWeight](metadata, "fit_transform_table")
        var index = 0
        var copy_index = 0
        return self._fit_transform_table_optional_routed(
            X, y, metadata, keys, index, List[Optional[Bool]](), copy_index,
        )

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.ProjectionFitMetadataWeight],
        copy_metadata: Dict[String, Bool],
    ) raises -> Self.LabeledOutput where conforms_to(
        Self, _OptionalRoutedTrainingLabeledOutput & _LabeledTrainingCopyRouter
    ) and Self.RoutesProjectionFitWeight and conforms_to(
        Self.ProjectionFitMetadataWeight, Copyable & Deinitable
    ):
        """Route fit weights and training copy requests in one projection."""
        if len(metadata) == 0:
            return self.fit_transform_table(X, y, metadata=copy_metadata)
        if len(copy_metadata) == 0:
            return self.fit_transform_table(X, y, metadata=metadata)
        var keys = self._training_weight_keys[True, Self.ProjectionFitMetadataWeight](
            metadata, "fit_transform_table",
        )
        var requests = _training_projection_copy_requests[True](self, copy_metadata, "fit_transform_table")
        var index = 0
        var copy_index = 0
        return self._fit_transform_table_optional_routed(X, y, metadata, keys, index, requests, copy_index)

    def _fit_transform_table_optional_routed[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        keys: List[Optional[String]], mut index: Int,
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.LabeledOutput where conforms_to(Self, _OptionalRoutedTrainingLabeledOutput):
        comptime if conforms_to(Self.Target, Copyable & Deinitable) and conforms_to(
            Self.P.Transformed, Deinitable
        ):
            var transformed = _fit_optional_routed_step(
                self.transformer, X, y, metadata, keys, index, copy_requests, copy_index,
            )
            ref final_input = rebind[Self.E.Input](transformed)
            comptime if conforms_to(Self.E, _OptionalRoutedTrainingLabeledOutput):
                return rebind_var[Self.LabeledOutput](self.estimator._fit_transform_table_optional_routed(
                    final_input, rebind[Optional[Self.E.Target]](y), metadata, keys, index, copy_requests, copy_index,
                ))
            else:
                comptime if conforms_to(Self.E, FitTransformProjectionWeightRouter):
                    comptime if W == Self.E.FitMetadataWeight:
                        if keys[index]:
                            comptime if conforms_to(Self.E, _TrainingProjectionCopyWeightRouter):
                                if len(copy_requests) > 0:
                                    return self.estimator._fit_transform_table_with_copy_and_weights(
                                        final_input, rebind[Optional[Self.E.Target]](y), metadata,
                                        copy_requests, copy_index,
                                    )
                            return self.estimator.fit_transform_table_with_routed_weights(
                                final_input, rebind[Optional[Self.E.Target]](y), metadata,
                            )
                if _fit_optional_weighted_step(self.estimator, final_input, metadata, keys[index]):
                    return self.estimator.transform_table(final_input)
                comptime if conforms_to(Self.E, _LabeledTrainingCopyRouter):
                    if len(copy_requests) > 0:
                        return self.estimator._fit_transform_table_with_copy(
                            final_input, rebind[Optional[Self.E.Target]](y), copy_requests, copy_index,
                        )
                return self.estimator.fit_transform_table(final_input, rebind[Optional[Self.E.Target]](y))
        else:
            comptime assert False, "pipeline needs copyable targets and destructible intermediate values"

    def transform(
        self, X: Self.Input,
    ) raises -> Self.Transformed where conforms_to(Self.E, TransformerMixin):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            comptime if conforms_to(Self.E, _PassthroughStep):
                return rebind_var[Self.Transformed](transformed^)
            else:
                return rebind_var[Self.Transformed](self.estimator.transform(rebind[Self.E.Input](transformed)))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def predict(
        self, X: Self.Input,
    ) raises -> Self.Prediction where conforms_to(Self.E, Predictor):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return self.estimator.predict(rebind[Self.E.Input](transformed))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def predict(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Prediction where conforms_to(Self, _PredictCopyRoutingPipeline):
        """Route copy requests for intermediate transforms and the final prediction."""
        if len(metadata) == 0:
            return self.predict(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_predict_copy(metadata, accepted, requests)
        _validate_copy_metadata("predict", len(metadata), len(accepted), unset)
        return self._predict_with_copy(X, requests, 0)

    def _resolve_predict_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _PredictCopyRoutingPipeline):
        return _resolve_prediction_copy[mutable_input](
            self.transformer, self.estimator, metadata, accepted, requests,
        )

    def _predict_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Prediction where conforms_to(Self, _PredictCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = step
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return self._finish_predict_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _predict_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Prediction where conforms_to(Self, _PredictCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = step
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return self._finish_predict_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _finish_predict_with_copy(
        self, var transformed: Self.P.Transformed, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Prediction where conforms_to(Self, _PredictCopyRoutingPipeline)
        and conforms_to(Self.P.Transformed, Deinitable):
        return _predict_final_with_copy(
            self.estimator, rebind[Self.E.Input](transformed), requests, step,
        )

    def _resolve_inference_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        var unset = _resolve_projection_step[mutable_input](
            self.transformer, metadata, accepted, requests,
        )
        comptime if conforms_to(Self.E, _InferenceCopyRoutingPipeline):
            var nested_unset = self.estimator._resolve_inference_copy[True](
                metadata, accepted, requests,
            )
            return unset or nested_unset
        return unset

    def _inference_copy_requests(
        self, metadata: Dict[String, Bool], method: String,
    ) raises -> List[Optional[Bool]]:
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_inference_copy(metadata, accepted, requests)
        _validate_copy_metadata(method, len(metadata), len(accepted), unset)
        return requests^

    def has_predict_proba(self) raises -> Bool where conforms_to(Self.E, ProbabilityAvailability):
        return self.estimator.has_predict_proba()

    def predict_proba(
        self, X: Self.Input,
    ) raises -> Self.Probabilities where conforms_to(Self.E, ProbabilityPredictor):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return self.estimator.predict_proba(rebind[Self.E.Input](transformed))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def predict_proba(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Probabilities where conforms_to(Self, _ProbabilityCopyRoutingPipeline):
        """Route transform copy requests before final inference."""
        if len(metadata) == 0:
            return self.predict_proba(X)
        var requests = self._inference_copy_requests(metadata, "predict_proba")
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = 0
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return self._finish_predict_proba_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _predict_proba_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Probabilities where conforms_to(Self, _ProbabilityCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = step
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return self._finish_predict_proba_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _finish_predict_proba_with_copy(
        self, var transformed: Self.P.Transformed, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Probabilities where conforms_to(Self, _ProbabilityCopyRoutingPipeline)
        and conforms_to(Self.P.Transformed, Deinitable):
        ref final_input = rebind[Self.E.Input](transformed)
        comptime if conforms_to(Self.E, _ProbabilityCopyRoutingPipeline):
            return self.estimator._predict_proba_mutable_with_copy(final_input, requests, step)
        else:
            return self.estimator.predict_proba(final_input)

    def predict_log_proba(
        self, X: Self.Input,
    ) raises -> Self.Probabilities where conforms_to(Self.E, LogProbabilityPredictor):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return self.estimator.predict_log_proba(rebind[Self.E.Input](transformed))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def predict_log_proba(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Probabilities where conforms_to(Self, _LogProbabilityCopyRoutingPipeline):
        """Route transform copy requests before final log-probability inference."""
        if len(metadata) == 0:
            return self.predict_log_proba(X)
        var requests = self._inference_copy_requests(metadata, "predict_log_proba")
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = 0
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return self._finish_predict_log_proba_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _predict_log_proba_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Probabilities where conforms_to(Self, _LogProbabilityCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = step
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return self._finish_predict_log_proba_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _finish_predict_log_proba_with_copy(
        self, var transformed: Self.P.Transformed, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Probabilities where conforms_to(Self, _LogProbabilityCopyRoutingPipeline)
        and conforms_to(Self.P.Transformed, Deinitable):
        ref final_input = rebind[Self.E.Input](transformed)
        comptime if conforms_to(Self.E, _LogProbabilityCopyRoutingPipeline):
            return self.estimator._predict_log_proba_mutable_with_copy(final_input, requests, step)
        else:
            return self.estimator.predict_log_proba(final_input)

    def decision_function(
        self, X: Self.Input,
    ) raises -> Self.Decision where conforms_to(Self.E, DecisionFunction):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return self.estimator.decision_function(rebind[Self.E.Input](transformed))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def decision_function(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Decision where conforms_to(Self, _DecisionCopyRoutingPipeline):
        """Route transform copy requests before final inference."""
        if len(metadata) == 0:
            return self.decision_function(X)
        var requests = self._inference_copy_requests(metadata, "decision_function")
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = 0
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return self._finish_decision_function_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _decision_function_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Decision where conforms_to(Self, _DecisionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = step
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return self._finish_decision_function_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _finish_decision_function_with_copy(
        self, var transformed: Self.P.Transformed, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Decision where conforms_to(Self, _DecisionCopyRoutingPipeline)
        and conforms_to(Self.P.Transformed, Deinitable):
        ref final_input = rebind[Self.E.Input](transformed)
        comptime if conforms_to(Self.E, _DecisionCopyRoutingPipeline):
            return self.estimator._decision_function_mutable_with_copy(final_input, requests, step)
        else:
            return self.estimator.decision_function(final_input)

    def score_samples(
        self, X: Self.Input,
    ) raises -> Self.SampleScores where conforms_to(Self.E, SampleScorer):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return self.estimator.score_samples(rebind[Self.E.Input](transformed))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Float64 where conforms_to(Self.E, UnsupervisedScorer):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return self.estimator.score(rebind[Self.E.Input](transformed), y)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None,
        *, sample_weight: Optional[Self.ScoreWeight],
    ) raises -> Float64 where conforms_to(Self.E, WeightedUnsupervisedScorer):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = self.transformer.transform(X)
            return self.estimator.score(
                rebind[Self.E.Input](transformed), y,
                sample_weight=rebind[Optional[Self.E.ScoreWeight]](sample_weight),
            )
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def get_score_request(self) -> SampleWeightRequest where conforms_to(
        Self.E, WeightedUnsupervisedScorer & ScoreMetadataRequestProvider
    ):
        return self.estimator.get_score_request()

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None,
        *, copy_metadata: Dict[String, Bool],
    ) raises -> Float64 where conforms_to(Self, _OptionalScoreCopyRoutingPipeline)
        and conforms_to(Self.ScoreWeight, Deinitable):
        """Route copy flags to transformers before scoring."""
        if len(copy_metadata) == 0:
            return self.score(X, y)
        return self._score_with_copy(X, y, None, copy_metadata)

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None,
        *, sample_weight: Optional[Self.ScoreWeight], copy_metadata: Dict[String, Bool],
    ) raises -> Float64 where conforms_to(Self, _OptionalScoreCopyRoutingPipeline)
        and conforms_to(Self.E, WeightedUnsupervisedScorer):
        """Route transform copy flags and pass explicit weights to the scorer."""
        if len(copy_metadata) == 0:
            return self.score(X, y, sample_weight=sample_weight)
        return self._score_with_copy(X, y, sample_weight, copy_metadata)

    def _resolve_score_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _OptionalScoreCopyRoutingPipeline):
        var unset = _resolve_projection_step[mutable_input](
            self.transformer, metadata, accepted, requests,
        )
        comptime if conforms_to(Self.E, _OptionalScoreCopyRoutingPipeline):
            var nested_unset = self.estimator._resolve_score_copy[True](
                metadata, accepted, requests,
            )
            return unset or nested_unset
        return unset

    def _score_with_copy(
        self, X: Self.Input, y: Optional[Self.Target],
        sample_weight: Optional[Self.ScoreWeight], copy_metadata: Dict[String, Bool],
    ) raises -> Float64 where conforms_to(Self, _OptionalScoreCopyRoutingPipeline):
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_score_copy(copy_metadata, accepted, requests)
        _validate_copy_metadata("score", len(copy_metadata), len(accepted), unset)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var index = 0
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return self._finish_score_with_copy(transformed^, y, sample_weight, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _score_mutable_with_copy(
        self, mut X: Self.Input, y: Optional[Self.Target],
        sample_weight: Optional[Self.ScoreWeight],
        requests: List[Optional[Bool]], index: Int,
    ) raises -> Float64 where conforms_to(Self, _OptionalScoreCopyRoutingPipeline):
        check_is_fitted(self)
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var next_index = index
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, next_index)
            return self._finish_score_with_copy(transformed^, y, sample_weight, requests, next_index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _finish_score_with_copy(
        self, var transformed: Self.P.Transformed, y: Optional[Self.Target],
        sample_weight: Optional[Self.ScoreWeight], requests: List[Optional[Bool]], index: Int,
    ) raises -> Float64 where conforms_to(Self, _OptionalScoreCopyRoutingPipeline)
        and conforms_to(Self.P.Transformed, Deinitable):
        ref input = rebind[Self.E.Input](transformed)
        comptime if conforms_to(Self.E, _OptionalScoreCopyRoutingPipeline):
            return self.estimator._score_mutable_with_copy(
                input, y, rebind[Optional[Self.E.ScoreWeight]](sample_weight),
                requests, index,
            )
        else:
            comptime if conforms_to(Self.E, WeightedUnsupervisedScorer):
                if sample_weight:
                    return self.estimator.score(
                        input, y,
                        sample_weight=rebind[Optional[Self.E.ScoreWeight]](sample_weight),
                    )
            return self.estimator.score(input, y)

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.ScoreWeight],
    ) raises -> Float64 where conforms_to(Self, ScoreMetadataRequestProvider)
        and conforms_to(Self.E, WeightedUnsupervisedScorer)
        and conforms_to(Self.ScoreWeight, Copyable & Deinitable):
        """Route requested weights to the terminal scorer before transforming X."""
        check_is_fitted(self)
        var weights = _resolve_score_weight(self.get_score_request(), metadata)
        return self.score(X, y, sample_weight=weights^)

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.ScoreWeight], copy_metadata: Dict[String, Bool],
    ) raises -> Float64 where conforms_to(
        Self, _OptionalScoreCopyRoutingPipeline & ScoreMetadataRequestProvider
    ) and conforms_to(Self.E, WeightedUnsupervisedScorer)
        and conforms_to(Self.ScoreWeight, Copyable & Deinitable):
        """Route prefix copy flags and terminal score weights."""
        check_is_fitted(self)
        var weights = _resolve_score_weight(self.get_score_request(), metadata)
        return self.score(X, y, sample_weight=weights^, copy_metadata=copy_metadata)

    def transform(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Transformed where conforms_to(Self, _ProjectionCopyRoutingPipeline):
        """Route copy metadata through the forward transforms."""
        if len(metadata) == 0:
            return self.transform(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_projection_copy(metadata, accepted, requests)
        _validate_copy_metadata("transform", len(metadata), len(accepted), unset)
        var index = 0
        return self._project_with_copy(X, requests, index)

    def transform_inplace(
        self, mut X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Transformed where conforms_to(Self, _ProjectionCopyPipeline):
        """Transform while allowing a requesting first step to mutate X."""
        if len(metadata) == 0:
            return self.transform(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_projection_copy[True](metadata, accepted, requests)
        _validate_copy_metadata("transform_inplace", len(metadata), len(accepted), unset)
        var index = 0
        return self._project_mutable_with_copy(X, requests, index)

    def _resolve_projection_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _ProjectionCopyRoutingPipeline):
        var prefix_unset = _resolve_projection_step[mutable_input](
            self.transformer, metadata, accepted, requests,
        )
        var final_unset = _resolve_projection_step[True](self.estimator, metadata, accepted, requests)
        return prefix_unset or final_unset

    def _project_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed where conforms_to(Self, _ProjectionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _project_step_with_copy(self.transformer, X, requests, index)
            return self._finish_projection_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _project_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed where conforms_to(Self, _ProjectionCopyRoutingPipeline):
        comptime if conforms_to(Self.P.Transformed, Deinitable):
            var transformed = _project_mutable_step_with_copy(self.transformer, X, requests, index)
            return self._finish_projection_with_copy(transformed^, requests, index)
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def _finish_projection_with_copy(
        self, var transformed: Self.P.Transformed, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed where conforms_to(Self, _ProjectionCopyRoutingPipeline)
        and conforms_to(Self.P.Transformed, Deinitable):
        comptime if conforms_to(Self.E, _PassthroughStep):
            return rebind_var[Self.Transformed](transformed^)
        else:
            ref input = rebind[Self.E.Input](transformed)
            return rebind_var[Self.Transformed](_project_mutable_step_with_copy(
                self.estimator, input, requests, index,
            ))

    def inverse_transform(
        self, X: Self.Transformed,
    ) raises -> Self.Input where conforms_to(Self.P, InverseTransformer) and conforms_to(Self.E, InverseTransformer):
        """Apply the children’s inverse transforms in reverse order."""
        check_is_fitted(self)
        comptime if conforms_to(Self.E.Input, Deinitable):
            var intermediate = self.estimator.inverse_transform(rebind[Self.E.Transformed](X))
            return self.transformer.inverse_transform(rebind[Self.P.Transformed](intermediate))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def inverse_transform(
        self, X: Self.Transformed, *, metadata: Dict[String, Bool],
    ) raises -> Self.Input where conforms_to(Self, _InverseCopyRoutingPipeline):
        """Route copy metadata to inverse transforms in reverse step order."""
        if len(metadata) == 0:
            return self.inverse_transform(X)
        check_is_fitted(self)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_inverse_copy(metadata, accepted, requests)
        _validate_copy_metadata("inverse_transform", len(metadata), len(accepted), unset)
        return self._inverse_with_copy(X, requests)

    def _resolve_inverse_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self, _InverseCopyRoutingPipeline):
        # Collect in forward step order so inverse execution can pop from the end.
        var prefix_unset = _resolve_inverse_step(self.transformer, metadata, accepted, requests)
        var final_unset = _resolve_inverse_step(self.estimator, metadata, accepted, requests)
        return prefix_unset or final_unset

    def _inverse_with_copy(
        self, X: Self.Transformed, mut requests: List[Optional[Bool]],
    ) raises -> Self.Input where conforms_to(Self, _InverseCopyRoutingPipeline):
        comptime if conforms_to(Self.E.Input, Deinitable):
            var intermediate = _inverse_step_with_copy(
                self.estimator, rebind[Self.E.Transformed](X), requests,
            )
            return _inverse_step_with_copy(
                self.transformer, rebind[Self.P.Transformed](intermediate), requests,
            )
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        return _pipeline_feature_names(
            self.transformer, self.estimator, self.transformer_name, self.estimator_name, input_features,
        )


comptime UnsupervisedPipeline[
    P: TransformerMixin & UnsupervisedEstimator & Deinitable,
    E: UnsupervisedEstimator & Deinitable,
] = TransformerPipeline[P, E]
