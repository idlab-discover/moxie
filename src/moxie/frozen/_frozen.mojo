"""Freeze an owned estimator and share its fitted state across clones."""
from std.collections import Set
from std.memory import ArcPointer
from moxie.base import (
    SampleWeightEstimator,
    TargetEstimator,
    TransformEstimator,
    BaseEstimator,
    InputEstimator,
    SupervisedEstimator,
    UnsupervisedEstimator,
    UnsupervisedScorer,
    WeightedUnsupervisedScorer,
    Predictor,
    SupervisedScorer,
    ClassifierMixin,
    ClassifierClasses,
    NumericClassifierClasses,
    RegressorMixin,
    TransformerMixin,
    LabeledTransform,
    TransformOutputProvider,
    InverseTransformer,
    ProbabilityAvailability,
    ProbabilityPredictor,
    LogProbabilityPredictor,
    DecisionFunction,
    EstimatorTags,
    EstimatorTagsProvider,
    FeatureImportancesProvider,
    get_tags,
    SampleScorer,
    DensityMixin,
    OutlierMixin,
    WeightedSupervisedEstimator,
    WeightedUnsupervisedEstimator,
    WeightedIncrementalClassifier,
    WeightedIncrementalRegressor,
    IncrementalClassifier,
    IncrementalRegressor,
    IncrementalTransformer,
    ClusterIdentity,
)
from moxie.utils.validation import FeatureNamesOut, InputFeatureCount
from moxie.multiclass._contracts import PairwiseInput
from moxie.pipeline._composition import (
    _PredictCopyRoutingPipeline, _ProjectionCopyPipeline,
    _InferenceCopyRoutingPipeline, _ProbabilityCopyRoutingPipeline,
    _LogProbabilityCopyRoutingPipeline, _DecisionCopyRoutingPipeline,
    _InverseCopyRoutingPipeline,
    _LabeledProjectionCopyPipeline, _OutputProjectionCopyPipeline,
)
from moxie.pipeline._sequential import (
    _OptionalScoreCopyRoutingPipeline, _ScoreCopyRoutingPipeline,
    _ScoreRoutingPipeline, _resolve_score_weight,
)
from moxie.pipeline._contracts import PipelineSlice, PipelineSteps, _SliceBound
from moxie.compose._base import NamedColumnTransformers
from moxie.metadata_routing import (
    ClassesRequest,
    FitMetadataRequestProvider,
    FitScoreMetadataRequest,
    FitScoreMetadataRequestProvider,
    InverseTransformCopyRequestProvider,
    MetadataRequest,
    MutableTransformCopyRequestProvider,
    MutableTransformOutputCopyRequest,
    MutableTransformTableCopyRequest,
    PartialFitClassesRequestProvider,
    PartialFitMetadataRequestProvider,
    PredictCopyRequestProvider,
    SampleWeightRequest,
    ScoreMetadataRequestProvider,
    TransformCopyRequestProvider,
    TransformOutputCopyRequest,
    TransformTableCopyRequest,
)
from moxie.utils.validation import check_is_fitted
from ._base import FrozenEstimatorAPI


struct FrozenPipelineSlice[
    Parent: PipelineSteps & Copyable & Deinitable,
    start: Int,
    stop: Int,
](Sized):
    """An immutable view of a contiguous range of frozen pipeline steps."""

    comptime _size = Self.stop - Self.start if Self.stop > Self.start else 0
    comptime Selected = Self.Parent if Self._size == 2 else Self.Parent.StepAt[Self.start]
    comptime Input where conforms_to(Self.Selected, InputEstimator) = Self.Selected.Input
    comptime Transformed where conforms_to(Self.Selected, TransformerMixin) = Self.Selected.Transformed
    comptime Prediction where conforms_to(Self.Selected, Predictor) = Self.Selected.Prediction
    comptime Probabilities where conforms_to(Self.Selected, ProbabilityPredictor) = Self.Selected.Probabilities

    var _parent: Self.Parent

    def __init__(out self, var parent: Self.Parent):
        comptime assert 0 <= Self.start and Self.start <= 2, "invalid pipeline slice start"
        comptime assert 0 <= Self.stop and Self.stop <= 2, "invalid pipeline slice stop"
        self._parent = parent^

    def _view[origin: ImmOrigin](
        ref[origin] self,
    ) -> PipelineSlice[Self.Parent, origin_of(self._parent), Self.start, Self.stop]:
        return PipelineSlice[Self.Parent, origin_of(self._parent), Self.start, Self.stop](
            Pointer(to=self._parent)
        )

    def __len__(self) -> Int:
        return len(self._view())

    def step[origin: ImmOrigin, //, index: Int](ref[origin] self) -> ref[self._parent] Self.Parent.StepAt[
        Self.start + (index + Self._size if index < 0 else index)
    ]:
        """Borrow the selected step at a position relative to this slice."""
        return self._view().step[index]()

    def named_step[origin: ImmOrigin, //, Step: BaseEstimator](
        ref[origin] self, name: StringSpan,
    ) raises -> ref[self._parent] Step:
        """Borrow a step by its original name and concrete type."""
        return self._view().named_step[Step](name)

    def estimator[origin: ImmOrigin](ref[origin] self) -> ref[origin] Self.Selected where Self._size > 0:
        """Borrow the estimator that executes this slice."""
        return rebind[ImmPointer[Self.Selected, origin]](
            Pointer(to=self._view().estimator())
        )[]

    def __sklearn_is_fitted__(self) -> Bool:
        return self._view().__sklearn_is_fitted__()

    def transform(
        self, X: Self.Input,
    ) raises -> Self.Transformed where Self._size > 0 and conforms_to(Self.Selected, TransformerMixin):
        return self._view().transform(X)

    def predict(
        self, X: Self.Input,
    ) raises -> Self.Prediction where Self._size > 0 and conforms_to(Self.Selected, Predictor):
        return self._view().predict(X)

    def predict_proba(
        self, X: Self.Input,
    ) raises -> Self.Probabilities where Self._size > 0 and conforms_to(Self.Selected, ProbabilityPredictor):
        return self._view().predict_proba(X)


@fieldwise_init
struct FrozenParams[E: BaseEstimator & Deinitable](Copyable, Movable):
    """Only the estimator handle; deep traversal never exposes inner params."""

    var _estimator: ArcPointer[Self.E]

    def estimator(self) -> ref[self._estimator] Self.E:
        """Borrow the wrapped estimator without allowing mutation."""
        return self._estimator[]


struct FrozenEstimator[E: BaseEstimator & Deinitable](
    ClassifierClasses where conforms_to(E, ClassifierClasses),
    ClassifierMixin where conforms_to(E, ClassifierMixin),
    ClusterIdentity where conforms_to(E, ClusterIdentity),
    Copyable,
    DecisionFunction where conforms_to(E, DecisionFunction),
    DensityMixin where conforms_to(E, DensityMixin),
    EstimatorTagsProvider where conforms_to(E, EstimatorTagsProvider),
    FeatureImportancesProvider where conforms_to(E, FeatureImportancesProvider),
    FeatureNamesOut where conforms_to(E, FeatureNamesOut),
    FitMetadataRequestProvider where conforms_to(E, FitMetadataRequestProvider),
    FitScoreMetadataRequestProvider where conforms_to(
        E, FitScoreMetadataRequestProvider
    ),
    FrozenEstimatorAPI,
    IncrementalClassifier where conforms_to(E, IncrementalClassifier),
    IncrementalRegressor where conforms_to(E, IncrementalRegressor),
    IncrementalTransformer where conforms_to(E, IncrementalTransformer),
    InputEstimator where conforms_to(E, InputEstimator),
    TargetEstimator where conforms_to(E, TargetEstimator),
    TransformEstimator where conforms_to(E, TransformEstimator),
    InputFeatureCount where conforms_to(E, InputFeatureCount),
    InverseTransformCopyRequestProvider where conforms_to(E, InverseTransformCopyRequestProvider),
    InverseTransformer where conforms_to(E, InverseTransformer),
    LabeledTransform where conforms_to(E, LabeledTransform),
    LogProbabilityPredictor where conforms_to(E, LogProbabilityPredictor),
    # Mojo considers the borrowed overload a candidate for the mutable witness.
    MutableTransformCopyRequestProvider where (
        conforms_to(E, MutableTransformCopyRequestProvider)
        and not conforms_to(E, TransformCopyRequestProvider)
    ),
    MutableTransformOutputCopyRequest where (
        conforms_to(E, MutableTransformOutputCopyRequest)
        and not conforms_to(E, TransformOutputCopyRequest)
        and not conforms_to(E, TransformCopyRequestProvider)
    ),
    MutableTransformTableCopyRequest where (
        conforms_to(E, MutableTransformTableCopyRequest)
        and not conforms_to(E, TransformTableCopyRequest)
        and not conforms_to(E, TransformCopyRequestProvider)
    ),
    _PredictCopyRoutingPipeline where conforms_to(E, _PredictCopyRoutingPipeline),
    _InferenceCopyRoutingPipeline where conforms_to(E, _InferenceCopyRoutingPipeline),
    _ProbabilityCopyRoutingPipeline where conforms_to(E, _ProbabilityCopyRoutingPipeline),
    _LogProbabilityCopyRoutingPipeline where conforms_to(E, _LogProbabilityCopyRoutingPipeline),
    _DecisionCopyRoutingPipeline where conforms_to(E, _DecisionCopyRoutingPipeline),
    _InverseCopyRoutingPipeline where conforms_to(E, _InverseCopyRoutingPipeline),
    _ScoreRoutingPipeline where conforms_to(E, _ScoreRoutingPipeline),
    _ScoreCopyRoutingPipeline where conforms_to(E, _ScoreCopyRoutingPipeline),
    _OptionalScoreCopyRoutingPipeline where conforms_to(E, _OptionalScoreCopyRoutingPipeline),
    _ProjectionCopyPipeline where conforms_to(E, _ProjectionCopyPipeline),
    _LabeledProjectionCopyPipeline where conforms_to(E, _LabeledProjectionCopyPipeline),
    _OutputProjectionCopyPipeline where conforms_to(E, _OutputProjectionCopyPipeline),
    NamedColumnTransformers where conforms_to(E, NamedColumnTransformers),
    NumericClassifierClasses where conforms_to(E, NumericClassifierClasses),
    OutlierMixin where conforms_to(E, OutlierMixin),
    PairwiseInput where conforms_to(E, PairwiseInput),
    PartialFitClassesRequestProvider where conforms_to(E, PartialFitClassesRequestProvider),
    PartialFitMetadataRequestProvider where conforms_to(E, PartialFitMetadataRequestProvider),
    PipelineSteps where conforms_to(E, PipelineSteps),
    PredictCopyRequestProvider where conforms_to(E, PredictCopyRequestProvider),
    Predictor where conforms_to(E, Predictor),
    ProbabilityAvailability where conforms_to(E, ProbabilityAvailability),
    ProbabilityPredictor where conforms_to(E, ProbabilityPredictor),
    RegressorMixin where conforms_to(E, RegressorMixin),
    SampleScorer where conforms_to(E, SampleScorer),
    ScoreMetadataRequestProvider where conforms_to(E, ScoreMetadataRequestProvider),
    SupervisedEstimator where conforms_to(E, SupervisedEstimator),
    SampleWeightEstimator where conforms_to(E, SampleWeightEstimator),
    SupervisedScorer where conforms_to(E, SupervisedScorer),
    TransformCopyRequestProvider where conforms_to(E, TransformCopyRequestProvider),
    TransformOutputCopyRequest where conforms_to(E, TransformOutputCopyRequest),
    TransformOutputProvider where conforms_to(E, TransformOutputProvider),
    TransformTableCopyRequest where conforms_to(E, TransformTableCopyRequest),
    TransformerMixin where conforms_to(E, TransformerMixin),
    UnsupervisedEstimator where conforms_to(E, UnsupervisedEstimator),
    UnsupervisedScorer where conforms_to(E, UnsupervisedScorer),
    WeightedIncrementalClassifier where conforms_to(E, WeightedIncrementalClassifier),
    WeightedIncrementalRegressor where conforms_to(E, WeightedIncrementalRegressor),
    WeightedSupervisedEstimator where conforms_to(
        E, WeightedSupervisedEstimator
    ),
    WeightedUnsupervisedEstimator where conforms_to(E, WeightedUnsupervisedEstimator),
    WeightedUnsupervisedScorer where conforms_to(E, WeightedUnsupervisedScorer),
):
    """No-op fit, preserved fitted clone, and conditional inference forwarding.

    Transfer an estimator with `FrozenEstimator(model^)`. Clones and parameter
    records share ownership. Explicit partial_fit updates that shared state.
    Replacement is local to this wrapper.
    See docs/frozen.md for the native ownership and capability contract.
    """

    comptime Classes = Self.E.Classes if conforms_to(
        Self.E, IncrementalClassifier
    ) else NoneType
    comptime FitWeight where conforms_to(
        Self.E, WeightedUnsupervisedEstimator
    ) = Self.E.FitWeight
    comptime FeatureImportances where conforms_to(
        Self.E, FeatureImportancesProvider
    ) = Self.E.FeatureImportances
    comptime Params = FrozenParams[Self.E]
    comptime PartialFitWeight = Self.E.PartialFitWeight if conforms_to(
        Self.E, WeightedIncrementalClassifier
    ) else (
        Self.E.PartialFitWeight if conforms_to(
            Self.E, WeightedIncrementalRegressor
        ) else NoneType
    )
    comptime Prefix where conforms_to(Self.E, PipelineSteps) = Self.E.Prefix
    comptime Final where conforms_to(Self.E, PipelineSteps) = Self.E.Final
    comptime ClassLabelDType where conforms_to(
        Self.E, NumericClassifierClasses
    ) = Self.E.ClassLabelDType
    comptime Input where conforms_to(Self.E, InputEstimator) = Self.E.Input
    comptime Target = Self.E.Target if conforms_to(Self.E, TargetEstimator) else NoneType
    comptime Prediction where conforms_to(Self.E, Predictor) = Self.E.Prediction
    comptime SampleWeight = Self.E.SampleWeight if conforms_to(
        Self.E, SupervisedScorer
    ) else (
        Self.E.SampleWeight if conforms_to(
            Self.E, WeightedSupervisedEstimator
        ) else NoneType
    )
    comptime ScoreWeight = Self.E.ScoreWeight if conforms_to(
        Self.E, WeightedUnsupervisedScorer
    ) else NoneType
    comptime Transformed where conforms_to(Self.E, TransformEstimator) = Self.E.Transformed
    comptime LabeledOutput where conforms_to(
        Self.E, LabeledTransform
    ) = Self.E.LabeledOutput
    comptime TransformOutput where conforms_to(
        Self.E, TransformOutputProvider
    ) = Self.E.TransformOutput
    comptime Probabilities where conforms_to(
        Self.E, ProbabilityPredictor
    ) = Self.E.Probabilities
    comptime Decision where conforms_to(
        Self.E, DecisionFunction
    ) = Self.E.Decision
    comptime SampleScores where conforms_to(
        Self.E, SampleScorer
    ) = Self.E.SampleScores

    var _estimator: ArcPointer[Self.E]

    def estimator(self) -> ref[self._estimator] Self.E:
        """Borrow the wrapped estimator without allowing mutation."""
        return self._estimator[]

    # The wrapper's borrowed ArcPointer keeps the pipeline and its steps alive.
    def _prefix_step[origin: ImmOrigin](
        ref[origin] self,
    ) -> ref[origin] Self.Prefix where conforms_to(Self.E, PipelineSteps):
        return Pointer(to=self._estimator[]._prefix_step()).unsafe_origin_cast[origin]()[]

    def _final_step[origin: ImmOrigin](
        ref[origin] self,
    ) -> ref[origin] Self.Final where conforms_to(Self.E, PipelineSteps):
        return Pointer(to=self._estimator[]._final_step()).unsafe_origin_cast[origin]()[]

    def _step_name(self, index: Int) -> String where conforms_to(
        Self.E, PipelineSteps
    ):
        return self._estimator[]._step_name(index)

    def slice[start: Int = 0, stop: Int = 2, stride: Int = 1](
        self,
    ) -> FrozenPipelineSlice[
        Self, _SliceBound[start, 2], _SliceBound[stop, 2]
    ] where conforms_to(Self.E, PipelineSteps):
        """Share a read-only half-open range with Python-style bound clipping."""
        comptime assert stride == 1, "pipeline slicing only supports a step of 1"
        return FrozenPipelineSlice[
            Self, _SliceBound[start, 2], _SliceBound[stop, 2]
        ](self.copy())

    def named_transformers_[T: TransformerMixin & Copyable & Deinitable](
        self, name: String,
    ) raises -> T where conforms_to(Self.E, NamedColumnTransformers):
        """Return a fitted column transformer child using Compose's copy semantics."""
        return self._estimator[].named_transformers_[T](name)

    def __init__(out self, var estimator: Self.E):
        self._estimator = ArcPointer(estimator^)

    def __init__(out self, params: Self.Params):
        self._estimator = params._estimator.copy()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self._estimator.copy())

    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self._estimator = params._estimator.copy()
        return self

    def set_params[
        origin: MutOrigin,
    ](
        ref[origin] self,
        *,
        var estimator: Self.E,
    ) raises -> ref[self] Self:
        self._estimator = ArcPointer(estimator^)
        return self

    def set_params[
        origin: MutOrigin,
    ](
        ref[origin] self,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) raises -> Self:
        return self.copy()

    def __sklearn_is_fitted__(self) -> Bool:
        return self._estimator[].__sklearn_is_fitted__()

    def __sklearn_tags__(self) -> EstimatorTags where conforms_to(
        Self.E, EstimatorTagsProvider
    ):
        """Preserve the child's tags and opt the wrapper out of estimator checks."""
        var tags = get_tags(self._estimator[])
        tags._skip_test = True
        return tags

    def pairwise_input(self) -> Bool where conforms_to(Self.E, PairwiseInput):
        """Report whether the child's current configuration consumes pairwise input."""
        return self._estimator[].pairwise_input()

    def get_metadata_routing(self) -> SampleWeightRequest where conforms_to(
        Self.E, FitMetadataRequestProvider
    ):
        """Return the child's fit-only sample-weight request."""
        return self._estimator[].get_metadata_routing()

    def get_metadata_routing(self) -> FitScoreMetadataRequest where conforms_to(
        Self.E, FitScoreMetadataRequestProvider
    ):
        """Return the child's fit and score sample-weight requests."""
        return self._estimator[].get_metadata_routing()

    def get_partial_fit_request(self) -> SampleWeightRequest where conforms_to(
        Self.E, PartialFitMetadataRequestProvider
    ):
        """Return the child's incremental sample-weight request."""
        return self._estimator[].get_partial_fit_request()

    def get_score_request(self) -> SampleWeightRequest where conforms_to(
        Self.E, ScoreMetadataRequestProvider
    ):
        """Return the child's independent score sample-weight request."""
        return self._estimator[].get_score_request()

    def get_partial_fit_classes_request(self) -> ClassesRequest where conforms_to(
        Self.E, PartialFitClassesRequestProvider
    ):
        """Return the child's incremental classes request."""
        return self._estimator[].get_partial_fit_classes_request()

    def get_classes(self) raises -> Self.Target where conforms_to(
        Self.E, ClassifierClasses
    ):
        return rebind_var[Self.Target](self._estimator[].get_classes())

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self where conforms_to(Self.E, SupervisedEstimator):
        check_is_fitted(self)
        return self

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self where conforms_to(Self.E, UnsupervisedEstimator):
        check_is_fitted(self)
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
        check_is_fitted(self)
        return self

    def fit[
        Features: AnyType,
        Targets: AnyType,
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Features,
        ref[y_origin] y: Targets,
    ) raises -> ref[self] Self:
        """The reference ignores even inputs outside the estimator's input type.
        """
        check_is_fitted(self)
        return self

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        *,
        ref[sample_weight_origin] sample_weight: Self.FitWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedUnsupervisedEstimator):
        check_is_fitted(self)
        return self

    def partial_fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self where conforms_to(Self.E, IncrementalRegressor):
        _ = self._estimator[].partial_fit(X, rebind[Self.E.Target](y))
        return self

    def partial_fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
    ) raises -> ref[self] Self where conforms_to(Self.E, IncrementalClassifier):
        _ = self._estimator[].partial_fit(
            X,
            rebind[Self.E.Target](y),
            rebind[Optional[Self.E.Classes]](classes),
        )
        return self

    def partial_fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
        weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        ref[weight_origin] sample_weight: Self.PartialFitWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedIncrementalRegressor):
        """Forward a weighted update to the shared regressor."""
        _ = self._estimator[].partial_fit(
            X,
            rebind[Self.E.Target](y),
            sample_weight=rebind[Self.E.PartialFitWeight](sample_weight),
        )
        return self

    def partial_fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
        weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *,
        ref[weight_origin] sample_weight: Self.PartialFitWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedIncrementalClassifier):
        """Forward a weighted update to the shared classifier."""
        _ = self._estimator[].partial_fit(
            X,
            rebind[Self.E.Target](y),
            rebind[Optional[Self.E.Classes]](classes),
            sample_weight=rebind[Self.E.PartialFitWeight](sample_weight),
        )
        return self

    def partial_fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self where conforms_to(Self.E, IncrementalTransformer):
        _ = self._estimator[].partial_fit(X, rebind[Optional[Self.E.Target]](y))
        return self

    def predict(
        self, X: Self.Input
    ) raises -> Self.Prediction where conforms_to(Self.E, Predictor):
        return self._estimator[].predict(X)

    def predict(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Prediction where conforms_to(Self.E, _PredictCopyRoutingPipeline):
        """Forward copy metadata through the wrapped pipeline."""
        return self._estimator[].predict(X, metadata=metadata)

    def _resolve_predict_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self.E, _PredictCopyRoutingPipeline):
        return self._estimator[]._resolve_predict_copy[mutable_input](
            metadata, accepted, requests,
        )

    def _predict_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Prediction where conforms_to(Self.E, _PredictCopyRoutingPipeline):
        return self._estimator[]._predict_with_copy(X, requests, step)

    def _predict_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Prediction where conforms_to(Self.E, _PredictCopyRoutingPipeline):
        return self._estimator[]._predict_mutable_with_copy(X, requests, step)

    def get_predict_request(self) -> MetadataRequest["copy"] where conforms_to(
        Self.E, PredictCopyRequestProvider
    ):
        """Return the child's predict copy request."""
        return self._estimator[].get_predict_request()

    def predict(
        self, mut X: Self.Input, *, copy: Optional[Bool]
    ) raises -> Self.Prediction where conforms_to(Self.E, PredictCopyRequestProvider):
        """Forward the resolved predict copy argument to the child."""
        return self._estimator[].predict(X, copy=copy)

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64 where conforms_to(Self.E, SupervisedScorer):
        # Under this constraint the conditional aliases name identical types.
        # rebind bridges the compiler's differently written type expressions.
        return self._estimator[].score(
            X,
            rebind[Self.E.Target](y),
            rebind[Optional[Self.E.SampleWeight]](sample_weight),
        )

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None
    ) raises -> Float64 where conforms_to(Self.E, UnsupervisedScorer):
        return self._estimator[].score(X, rebind[Optional[Self.E.Target]](y))

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None,
        *, sample_weight: Optional[Self.ScoreWeight],
    ) raises -> Float64 where conforms_to(Self.E, WeightedUnsupervisedScorer):
        return self._estimator[].score(
            X, rebind[Optional[Self.E.Target]](y),
            sample_weight=rebind[Optional[Self.E.ScoreWeight]](sample_weight),
        )

    def _score_weight_request(self) -> SampleWeightRequest where conforms_to(
        Self.E, _ScoreRoutingPipeline
    ):
        return self._estimator[]._score_weight_request()

    def score(
        self, X: Self.Input, y: Self.Target,
        *, metadata: Dict[String, Self.SampleWeight],
    ) raises -> Float64 where conforms_to(Self.E, _ScoreRoutingPipeline)
        and conforms_to(Self.SampleWeight, Copyable & Deinitable):
        check_is_fitted(self)
        var weights = _resolve_score_weight(self._score_weight_request(), metadata)
        return self.score(X, y, sample_weight=weights^)

    def score(
        self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
        *, copy_metadata: Dict[String, Bool],
    ) raises -> Float64 where conforms_to(Self.E, _ScoreCopyRoutingPipeline):
        return self._estimator[].score(
            X, rebind[Self.E.Target](y),
            rebind[Optional[Self.E.SampleWeight]](sample_weight),
            copy_metadata=copy_metadata,
        )

    def score(
        self, X: Self.Input, y: Self.Target,
        *, metadata: Dict[String, Self.SampleWeight], copy_metadata: Dict[String, Bool],
    ) raises -> Float64 where conforms_to(Self.E, _ScoreRoutingPipeline & _ScoreCopyRoutingPipeline)
        and conforms_to(Self.SampleWeight, Copyable & Deinitable):
        check_is_fitted(self)
        var weights = _resolve_score_weight(self._score_weight_request(), metadata)
        return self.score(X, y, sample_weight=weights^, copy_metadata=copy_metadata)

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.ScoreWeight],
    ) raises -> Float64 where conforms_to(Self.E, WeightedUnsupervisedScorer & ScoreMetadataRequestProvider)
        and conforms_to(Self.ScoreWeight, Copyable & Deinitable):
        check_is_fitted(self)
        var weights = _resolve_score_weight(self.get_score_request(), metadata)
        return self.score(X, y, sample_weight=weights^)

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None,
        *, copy_metadata: Dict[String, Bool],
    ) raises -> Float64 where conforms_to(Self.E, _OptionalScoreCopyRoutingPipeline)
        and conforms_to(Self.ScoreWeight, Deinitable):
        if len(copy_metadata) == 0:
            return self.score(X, y)
        return self._score_with_copy(X, y, None, copy_metadata)

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None,
        *, sample_weight: Optional[Self.ScoreWeight], copy_metadata: Dict[String, Bool],
    ) raises -> Float64 where conforms_to(Self.E, WeightedUnsupervisedScorer & _OptionalScoreCopyRoutingPipeline):
        if len(copy_metadata) == 0:
            return self.score(X, y, sample_weight=sample_weight)
        return self._score_with_copy(X, y, sample_weight, copy_metadata)

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.ScoreWeight], copy_metadata: Dict[String, Bool],
    ) raises -> Float64 where conforms_to(
        Self.E, WeightedUnsupervisedScorer & ScoreMetadataRequestProvider & _OptionalScoreCopyRoutingPipeline
    ) and conforms_to(Self.ScoreWeight, Copyable & Deinitable):
        check_is_fitted(self)
        var weights = _resolve_score_weight(self.get_score_request(), metadata)
        return self.score(X, y, sample_weight=weights^, copy_metadata=copy_metadata)

    def _resolve_score_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(
        Self.E, _ScoreCopyRoutingPipeline
    ) or conforms_to(Self.E, _OptionalScoreCopyRoutingPipeline):
        comptime if conforms_to(Self.E, _ScoreCopyRoutingPipeline):
            return self._estimator[]._resolve_score_copy[mutable_input](
                metadata, accepted, requests,
            )
        elif conforms_to(Self.E, _OptionalScoreCopyRoutingPipeline):
            return self._estimator[]._resolve_score_copy[mutable_input](
                metadata, accepted, requests,
            )
        else:
            comptime assert False, "pipeline must support score copy routing"

    def _score_with_copy(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
        requests: List[Optional[Bool]], step: Int,
    ) raises -> Float64 where conforms_to(Self.E, _ScoreCopyRoutingPipeline):
        return self._estimator[]._score_with_copy(
            X, rebind[Self.E.Target](y),
            rebind[Optional[Self.E.SampleWeight]](sample_weight), requests, step,
        )

    def _score_mutable_with_copy(
        self, mut X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
        requests: List[Optional[Bool]], step: Int,
    ) raises -> Float64 where conforms_to(Self.E, _ScoreCopyRoutingPipeline):
        return self._estimator[]._score_mutable_with_copy(
            X, rebind[Self.E.Target](y),
            rebind[Optional[Self.E.SampleWeight]](sample_weight), requests, step,
        )

    def _score_with_copy(
        self, X: Self.Input, y: Optional[Self.Target],
        sample_weight: Optional[Self.ScoreWeight], copy_metadata: Dict[String, Bool],
    ) raises -> Float64 where conforms_to(Self.E, _OptionalScoreCopyRoutingPipeline):
        return self._estimator[]._score_with_copy(
            X, rebind[Optional[Self.E.Target]](y),
            rebind[Optional[Self.E.ScoreWeight]](sample_weight), copy_metadata,
        )

    def _score_mutable_with_copy(
        self, mut X: Self.Input, y: Optional[Self.Target],
        sample_weight: Optional[Self.ScoreWeight], requests: List[Optional[Bool]], index: Int,
    ) raises -> Float64 where conforms_to(Self.E, _OptionalScoreCopyRoutingPipeline):
        return self._estimator[]._score_mutable_with_copy(
            X, rebind[Optional[Self.E.Target]](y),
            rebind[Optional[Self.E.ScoreWeight]](sample_weight), requests, index,
        )

    def has_predict_proba(self) raises -> Bool where conforms_to(
        Self.E, ProbabilityAvailability
    ):
        return self._estimator[].has_predict_proba()

    def predict_proba(
        self, X: Self.Input
    ) raises -> Self.Probabilities where conforms_to(
        Self.E, ProbabilityPredictor
    ):
        return self._estimator[].predict_proba(X)

    def predict_log_proba(
        self, X: Self.Input
    ) raises -> Self.Probabilities where conforms_to(
        Self.E, LogProbabilityPredictor
    ):
        return self._estimator[].predict_log_proba(X)

    def decision_function(
        self, X: Self.Input
    ) raises -> Self.Decision where conforms_to(Self.E, DecisionFunction):
        return self._estimator[].decision_function(X)

    def _resolve_inference_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self.E, _InferenceCopyRoutingPipeline):
        return self._estimator[]._resolve_inference_copy[mutable_input](
            metadata, accepted, requests,
        )

    def predict_proba(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Probabilities where conforms_to(Self.E, _ProbabilityCopyRoutingPipeline):
        """Forward copy metadata through the wrapped pipeline."""
        return self._estimator[].predict_proba(X, metadata=metadata)

    def _predict_proba_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Probabilities where conforms_to(Self.E, _ProbabilityCopyRoutingPipeline):
        return self._estimator[]._predict_proba_mutable_with_copy(X, requests, step)

    def predict_log_proba(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Probabilities where conforms_to(Self.E, _LogProbabilityCopyRoutingPipeline):
        """Forward copy metadata through the wrapped pipeline."""
        return self._estimator[].predict_log_proba(X, metadata=metadata)

    def _predict_log_proba_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Probabilities where conforms_to(Self.E, _LogProbabilityCopyRoutingPipeline):
        return self._estimator[]._predict_log_proba_mutable_with_copy(X, requests, step)

    def decision_function(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Decision where conforms_to(Self.E, _DecisionCopyRoutingPipeline):
        """Forward copy metadata through the wrapped pipeline."""
        return self._estimator[].decision_function(X, metadata=metadata)

    def _decision_function_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], step: Int,
    ) raises -> Self.Decision where conforms_to(Self.E, _DecisionCopyRoutingPipeline):
        return self._estimator[]._decision_function_mutable_with_copy(X, requests, step)

    def transform(
        self, X: Self.Input
    ) raises -> Self.Transformed where conforms_to(Self.E, TransformerMixin):
        return self._estimator[].transform(X)

    def transform(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Transformed where conforms_to(Self.E, _ProjectionCopyPipeline):
        return self._estimator[].transform(X, metadata=metadata)

    def transform_inplace(
        self, mut X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.Transformed where conforms_to(Self.E, _ProjectionCopyPipeline):
        return self._estimator[].transform_inplace(X, metadata=metadata)

    def _resolve_projection_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self.E, _ProjectionCopyPipeline):
        return self._estimator[]._resolve_projection_copy[mutable_input](
            metadata, accepted, requests,
        )

    def _project_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed where conforms_to(Self.E, _ProjectionCopyPipeline):
        return self._estimator[]._project_with_copy(X, requests, index)

    def _project_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed where conforms_to(Self.E, _ProjectionCopyPipeline):
        return self._estimator[]._project_mutable_with_copy(X, requests, index)

    def get_transform_request(self) -> MetadataRequest["copy"] where conforms_to(
        Self.E, TransformCopyRequestProvider
    ):
        """Return the child's transform copy request."""
        return self._estimator[].get_transform_request()

    def get_transform_request(self) -> MetadataRequest["copy"] where (
        conforms_to(Self.E, MutableTransformCopyRequestProvider)
        and not conforms_to(Self.E, TransformCopyRequestProvider)
    ):
        """Return the child's mutable transform copy request."""
        return self._estimator[].get_transform_request()

    def transform(
        self, mut X: Self.Input, *, copy: Optional[Bool]
    ) raises -> Self.Transformed where (
        conforms_to(Self.E, MutableTransformCopyRequestProvider)
        and not conforms_to(Self.E, TransformCopyRequestProvider)
    ):
        """Forward the resolved copy argument with a mutable input borrow."""
        return self._estimator[].transform(X, copy=copy)

    def transform(
        self, X: Self.Input, copy: Optional[Bool]
    ) raises -> Self.Transformed where conforms_to(Self.E, TransformCopyRequestProvider):
        """Forward the resolved copy argument to the frozen transformer."""
        return self._estimator[].transform(X, copy=copy)

    def inverse_transform(
        self, X: Self.Transformed
    ) raises -> Self.Input where conforms_to(Self.E, InverseTransformer):
        return self._estimator[].inverse_transform(X)

    def inverse_transform(
        self, X: Self.Transformed, *, metadata: Dict[String, Bool],
    ) raises -> Self.Input where conforms_to(Self.E, _InverseCopyRoutingPipeline):
        """Forward inverse copy metadata through the wrapped pipeline."""
        return self._estimator[].inverse_transform(X, metadata=metadata)

    def _resolve_inverse_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self.E, _InverseCopyRoutingPipeline):
        return self._estimator[]._resolve_inverse_copy(metadata, accepted, requests)

    def _inverse_with_copy(
        self, X: Self.Transformed, mut requests: List[Optional[Bool]],
    ) raises -> Self.Input where conforms_to(Self.E, _InverseCopyRoutingPipeline):
        return self._estimator[]._inverse_with_copy(X, requests)

    def transform_table(
        self, X: Self.Input,
    ) raises -> Self.LabeledOutput where conforms_to(Self.E, LabeledTransform):
        """Return the child's labeled inference result."""
        return self._estimator[].transform_table(X)

    def transform_table(
        self, X: Self.Input, *, copy: Optional[Bool],
    ) raises -> Self.LabeledOutput where conforms_to(
        Self.E, TransformTableCopyRequest
    ):
        """Forward the resolved copy argument with a borrowed input."""
        return self._estimator[].transform_table(X, copy=copy)

    def transform_table(
        self, mut X: Self.Input, *, copy: Optional[Bool],
    ) raises -> Self.LabeledOutput where (
        conforms_to(Self.E, MutableTransformTableCopyRequest)
        and not conforms_to(Self.E, TransformTableCopyRequest)
    ):
        """Forward the resolved copy argument with a mutable input borrow."""
        return self._estimator[].transform_table(X, copy=copy)

    def transform_output(
        self, X: Self.Input,
    ) raises -> Self.TransformOutput where conforms_to(
        Self.E, TransformOutputProvider
    ):
        """Return the inference result in the child's configured container."""
        return self._estimator[].transform_output(X)

    def transform_output(
        self, X: Self.Input, *, copy: Optional[Bool],
    ) raises -> Self.TransformOutput where conforms_to(
        Self.E, TransformOutputCopyRequest
    ):
        """Forward the resolved copy argument with a borrowed input."""
        return self._estimator[].transform_output(X, copy=copy)

    def transform_output(
        self, mut X: Self.Input, *, copy: Optional[Bool],
    ) raises -> Self.TransformOutput where (
        conforms_to(Self.E, MutableTransformOutputCopyRequest)
        and not conforms_to(Self.E, TransformOutputCopyRequest)
    ):
        """Forward the resolved copy argument with a mutable input borrow."""
        return self._estimator[].transform_output(X, copy=copy)

    def transform_table(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.LabeledOutput where conforms_to(Self.E, _LabeledProjectionCopyPipeline):
        return self._estimator[].transform_table(X, metadata=metadata)

    def transform_table_inplace(
        self, mut X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.LabeledOutput where conforms_to(Self.E, _LabeledProjectionCopyPipeline):
        return self._estimator[].transform_table_inplace(X, metadata=metadata)

    def _resolve_labeled_projection_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self.E, _LabeledProjectionCopyPipeline):
        return self._estimator[]._resolve_labeled_projection_copy[mutable_input](
            metadata, accepted, requests,
        )

    def _project_table_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.LabeledOutput where conforms_to(Self.E, _LabeledProjectionCopyPipeline):
        return self._estimator[]._project_table_with_copy(X, requests, index)

    def _project_mutable_table_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.LabeledOutput where conforms_to(Self.E, _LabeledProjectionCopyPipeline):
        return self._estimator[]._project_mutable_table_with_copy(X, requests, index)

    def transform_output(
        self, X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.TransformOutput where conforms_to(Self.E, _OutputProjectionCopyPipeline):
        return self._estimator[].transform_output(X, metadata=metadata)

    def transform_output_inplace(
        self, mut X: Self.Input, *, metadata: Dict[String, Bool],
    ) raises -> Self.TransformOutput where conforms_to(Self.E, _OutputProjectionCopyPipeline):
        return self._estimator[].transform_output_inplace(X, metadata=metadata)

    def _resolve_output_projection_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool where conforms_to(Self.E, _OutputProjectionCopyPipeline):
        return self._estimator[]._resolve_output_projection_copy[mutable_input](
            metadata, accepted, requests,
        )

    def _project_output_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.TransformOutput where conforms_to(Self.E, _OutputProjectionCopyPipeline):
        return self._estimator[]._project_output_with_copy(X, requests, index)

    def _project_output_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.TransformOutput where conforms_to(Self.E, _OutputProjectionCopyPipeline):
        return self._estimator[]._project_output_mutable_with_copy(X, requests, index)

    def get_inverse_transform_request(self) -> MetadataRequest["copy"] where conforms_to(
        Self.E, InverseTransformCopyRequestProvider
    ):
        """Return the child's inverse transform copy request."""
        return self._estimator[].get_inverse_transform_request()

    def inverse_transform(
        self, X: Self.Transformed, copy: Optional[Bool],
    ) raises -> Self.Input where conforms_to(Self.E, InverseTransformCopyRequestProvider):
        """Forward the resolved inverse transform copy argument to the child."""
        return self._estimator[].inverse_transform(X, copy=copy)

    def score_samples(
        self, X: Self.Input
    ) raises -> Self.SampleScores where conforms_to(Self.E, SampleScorer):
        return self._estimator[].score_samples(X)

    def get_feature_importances(
        self,
    ) raises -> Self.FeatureImportances where conforms_to(Self.E, FeatureImportancesProvider):
        """Return the child's owned feature importances in input order."""
        return self._estimator[].get_feature_importances()

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None
    ) raises -> List[String] where conforms_to(Self.E, FeatureNamesOut):
        return self._estimator[].get_feature_names_out(input_features)

    def get_n_features_in(
        self,
    ) raises -> Int where conforms_to(Self.E, InputFeatureCount):
        return self._estimator[].get_n_features_in()
