"""Typed metadata requests for estimator methods."""

from std.utils import Variant

from moxie.base import (
    BaseEstimator,
    ConfigurableTransformOutput,
    FitPredictor,
    FitTransformer,
    InverseTransformer,
    LabeledTransform,
    LabeledTransformer,
    Predictor,
    SupervisedEstimator,
    TransformOutputProvider,
    TransformerMixin,
    UnsupervisedEstimator,
)


comptime _UNCHANGED = "$UNCHANGED$"
comptime MetadataRequestValue = Variant[Bool, String, NoneType]
comptime SampleWeightRequestValue = MetadataRequestValue


struct MetadataRequestUpdate(Copyable, Movable):
    """Setter input. The default retains the previous request."""

    var _value: MetadataRequestValue

    def __init__(out self):
        self._value = String(_UNCHANGED)

    @implicit
    def __init__(out self, value: Bool):
        self._value = value

    @implicit
    def __init__(out self, var alias_name: String):
        self._value = alias_name^

    @implicit
    def __init__(out self, value: NoneType._mlir_type):
        self._value = NoneType()


struct MetadataRequest[key: String](Copyable, Movable):
    """A method's validated request for one named argument."""

    var _value: MetadataRequestValue

    def __init__(out self):
        self._value = NoneType()

    def __init__(out self, requested: Bool):
        """Construct an explicit request or refusal for the standard key."""
        self._value = requested

    def value(self) -> MetadataRequestValue:
        """Return the stored request as an independent value."""
        return self._value.copy()

    def set(mut self, request: MetadataRequestUpdate) raises:
        if request._value.isa[String]():
            ref name = request._value[String]
            if name == _UNCHANGED:
                return
            if name == Self.key:
                self._value = True
                return
            if name.byte_length() == 0:
                raise Error("ValueError: metadata alias must be an ASCII identifier")
            for i in range(name.byte_length()):
                var c = name[byte=i]
                if not (
                    (c >= "a" and c <= "z")
                    or (c >= "A" and c <= "Z")
                    or c == "_"
                    or (i > 0 and c >= "0" and c <= "9")
                ):
                    raise Error("ValueError: metadata alias must be an ASCII identifier")
        self._value = request._value.copy()

    def requested_name(self) -> Optional[String]:
        """Return the name a parent should use when the request consumes the argument."""
        if self._value.isa[String]():
            return self._value[String].copy()
        elif self._value.isa[Bool]() and self._value[Bool]:
            return Self.key
        return None

    def route[T: Copyable & Deinitable](
        self, metadata: Dict[String, T]
    ) raises -> Optional[T]:
        """Resolve the argument from a parent's validated metadata."""
        if self._value.isa[NoneType]() and Self.key in metadata:
            raise Error("UnsetMetadataPassedError: " + Self.key + " was not requested")
        var name = self.requested_name()
        if name and name.value() in metadata:
            return metadata[name.value()].copy()
        return None


comptime SampleWeightUpdate = MetadataRequestUpdate
comptime ClassesUpdate = MetadataRequestUpdate
comptime SampleWeightRequest = MetadataRequest["sample_weight"]
comptime ClassesRequest = MetadataRequest["classes"]
comptime GroupsRequest = MetadataRequest["groups"]


@fieldwise_init
struct FitScoreMetadataRequest(Copyable, Movable):
    """Independent requests for a supervised estimator's fit and score."""

    var fit: SampleWeightRequest
    var score: SampleWeightRequest


trait FitMetadataRequestProvider(BaseEstimator):
    """Expose a fit-only sample-weight request to generic parents."""

    def get_metadata_routing(self) -> SampleWeightRequest:
        """Return an independently owned snapshot of the fit request."""
        ...


trait FitPredictWeightRequestProvider(FitPredictor, FitMetadataRequestProvider):
    """Accept sample weights in fit_predict under the same request as fit."""

    comptime FitPredictWeight: Copyable & Deinitable

    def fit_predict(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, sample_weight: Self.FitPredictWeight,
    ) raises -> Self.Labels:
        ...


trait FitScoreMetadataRequestProvider(BaseEstimator):
    """Expose fit and score sample-weight requests to generic parents."""

    def get_metadata_routing(self) -> FitScoreMetadataRequest:
        """Return an independently owned snapshot of both method requests."""
        ...


trait ScoreMetadataRequestProvider(BaseEstimator):
    """Expose a score sample-weight request independently of fit metadata."""

    def get_score_request(self) -> SampleWeightRequest:
        """Return an independently owned snapshot of the score request."""
        ...


trait FitWeightRouter(SupervisedEstimator):
    """Accept separately requested fit weights for an estimator and its children."""

    comptime FitMetadataWeight: Copyable & Deinitable

    def get_fit_weight_requests(self) -> List[SampleWeightRequest]:
        """Return each consumer's request so the parent can validate all keys."""
        ...

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises:
        """Fit from parent-validated metadata, consuming only this route's keys."""
        ...


trait FitTransformWeightRouter(FitTransformer):
    """Accept separately requested fit weights while transforming training rows."""

    comptime FitMetadataWeight: AnyType

    def get_fit_weight_requests(self) -> List[SampleWeightRequest]:
        """Return each consumer's request so the parent can validate all keys."""
        ...

    def fit_transform_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target],
        metadata: Dict[String, W],
    ) raises -> Self.Transformed:
        """Transform training rows after fitting with parent-validated metadata."""
        ...


trait FitGroupsRequestProvider(SupervisedEstimator):
    """Expose and accept row groups for a supervised fit."""

    comptime FitGroups: Copyable & Deinitable

    def get_fit_groups_request(self) -> GroupsRequest:
        """Return an owned snapshot of the groups request."""
        ...

    def fit_with_groups(
        mut self, X: Self.Input, y: Self.Target, *, var groups: Self.FitGroups,
    ) raises:
        ...


trait FitGroupsWeightRouter(FitGroupsRequestProvider, FitWeightRouter):
    """Consume row groups and fit weights in the same supervised fit."""

    def fit_with_routed_groups_and_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
        *, var groups: Optional[Self.FitGroups],
    ) raises:
        """Consume this route's groups and keys from parent-validated metadata."""
        ...


trait FitTransformGroupsRequestProvider(FitTransformer):
    """Expose and accept row groups for a training transform."""

    comptime FitTransformGroups: Copyable & Deinitable

    def get_fit_transform_groups_request(self) -> GroupsRequest:
        """Return an owned snapshot of the groups request."""
        ...

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target],
        *, groups: Self.FitTransformGroups,
    ) raises -> Self.Transformed:
        ...


trait UnsupervisedFitWeightRouter(FitTransformWeightRouter, UnsupervisedEstimator):
    """Expose the training transform's requests through ordinary fit as well."""

    def fit_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target],
        metadata: Dict[String, W],
    ) raises:
        """Fit from parent-validated metadata without replaying a transform."""
        ...


trait FitTransformProjectionWeightRouter(
    FitTransformWeightRouter, ConfigurableTransformOutput, LabeledTransformer,
):
    """Project weighted training results into labeled and selected output containers."""

    def fit_transform_output_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
    ) raises -> Self.TransformOutput:
        ...

    def fit_transform_table_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
    ) raises -> Self.LabeledOutput:
        ...


trait PartialFitMetadataRequestProvider(BaseEstimator):
    """Expose an incremental sample-weight request to generic parents."""

    def get_partial_fit_request(self) -> SampleWeightRequest:
        """Return an independently owned snapshot of the partial-fit request."""
        ...


trait PartialFitClassesRequestProvider(BaseEstimator):
    """Expose the incremental classes request to generic parents."""

    def get_partial_fit_classes_request(self) -> ClassesRequest:
        """Return an independently owned snapshot of the classes request."""
        ...


trait TransformCopyRequestProvider(TransformerMixin):
    """Expose and accept a transform copy request for typed parents."""

    def get_transform_request(self) -> MetadataRequest["copy"]:
        """Return an independently owned snapshot of the transform request."""
        ...

    def transform(self, X: Self.Input, copy: Optional[Bool]) raises -> Self.Transformed:
        """Transform with the resolved copy argument."""
        ...


trait TransformOutputCopyRequest(
    TransformCopyRequestProvider, TransformOutputProvider,
):
    """Use the borrowed-input copy request for the selected result container."""

    def transform_output(
        self, X: Self.Input, *, copy: Optional[Bool],
    ) raises -> Self.TransformOutput:
        ...


trait TransformOutputCopyRequestProvider(
    TransformOutputCopyRequest, ConfigurableTransformOutput,
):
    """Expose inference copy requests and the corresponding training output."""

    pass


trait TransformTableCopyRequest(
    TransformCopyRequestProvider, LabeledTransform,
):
    """Use the borrowed-input copy request for the labeled result."""

    def transform_table(
        self, X: Self.Input, *, copy: Optional[Bool],
    ) raises -> Self.LabeledOutput:
        ...


trait TransformTableCopyRequestProvider(
    TransformTableCopyRequest, LabeledTransformer,
):
    """Expose inference copy requests and the corresponding training output."""

    pass


trait MutableTransformCopyRequestProvider(TransformerMixin):
    """Expose transform copy metadata for a transform that may mutate its input."""

    def get_transform_request(self) -> MetadataRequest["copy"]:
        """Return an independently owned snapshot of the transform request."""
        ...

    def transform(
        self, mut X: Self.Input, *, copy: Optional[Bool]
    ) raises -> Self.Transformed:
        """Transform with the resolved copy argument, which may allow mutation of X."""
        ...


trait MutableTransformOutputCopyRequest(
    MutableTransformCopyRequestProvider, TransformOutputProvider,
):
    """Use the same copy request for the runtime-selected transform result."""

    def transform_output(
        self, mut X: Self.Input, *, copy: Optional[Bool],
    ) raises -> Self.TransformOutput:
        """Return the selected output, allowing mutation when copy is false."""
        ...


trait MutableTransformOutputCopyRequestProvider(
    MutableTransformOutputCopyRequest, ConfigurableTransformOutput,
):
    """Expose inference copy requests and the corresponding training output."""

    pass


trait MutableTransformTableCopyRequest(
    MutableTransformCopyRequestProvider, LabeledTransform,
):
    """Use the same copy request for the statically labeled transform result."""

    def transform_table(
        self, mut X: Self.Input, *, copy: Optional[Bool],
    ) raises -> Self.LabeledOutput:
        """Return labeled output, allowing mutation when copy is false."""
        ...


trait MutableTransformTableCopyRequestProvider(
    MutableTransformTableCopyRequest, LabeledTransformer,
):
    """Expose inference copy requests and the corresponding training output."""

    pass


trait InverseTransformCopyRequestProvider(InverseTransformer):
    """Expose inverse-transform copy metadata for typed parents."""

    def get_inverse_transform_request(self) -> MetadataRequest["copy"]:
        """Return an independently owned snapshot of the inverse request."""
        ...

    def inverse_transform(
        self, X: Self.Transformed, copy: Optional[Bool],
    ) raises -> Self.Input:
        """Apply the inverse transform with the resolved copy argument."""
        ...


trait PredictCopyRequestProvider(Predictor):
    """Expose and accept a predict copy request for typed callers."""

    def get_predict_request(self) -> MetadataRequest["copy"]:
        """Return an independently owned snapshot of the predict request."""
        ...

    def predict(self, mut X: Self.Input, *, copy: Optional[Bool]) raises -> Self.Prediction:
        """Predict with the resolved copy argument, which may allow mutation of X."""
        ...
