# SPDX-License-Identifier: BSD-3-Clause
"""Contract and generic bridge for dense classifiers used by calibration."""
import numojo as nm
from std.memory import ArcPointer
from std.math import isfinite
from ._classifier_targets import NumericListTarget
from ._calibration_algorithms import Array, vector
from ._calibration_display import CalibrationDisplayEstimator
from ._labels import StringEncoding, StringTarget
from ._naive_bayes_dense import NumericDomain
from ._pipeline_contracts import PipelineSteps
from .base import (
    BaseEstimator,
    ClassifierClasses,
    ClassifierMixin,
    DecisionFunction,
    ProbabilityPredictor,
    WeightedSupervisedEstimator,
    clone,
)
from .frozen._base import FrozenEstimatorAPI
from .frozen._frozen import FrozenEstimator
from .metadata_routing import (
    FitMetadataRequestProvider,
    FitScoreMetadataRequestProvider,
    FitWeightRouter,
    SampleWeightRequest,
)
from .svm._linear import LinearSVC
from .svm._c_svm import SVC
from .svm._nu_svm import NuSVC
from .utils.validation import check_is_fitted


def _check_svc_response[
    E: BaseEstimator, //, Label: Copyable & Comparable & Deinitable,
](
    estimator: E,
) raises:
    comptime if E == SVC[Label]:
        ref model = rebind[SVC[Label]](estimator)
        if model.kernel == "precomputed" or model.kernel == "callable":
            raise Error("ValueError: calibration requires SVC feature input")
        if len(model.classes_) > 2 and model.decision_function_shape == "ovo":
            raise Error("ValueError: multiclass SVC calibration requires ovr scores")
    elif E == FrozenEstimator[SVC[Label]]:
        ref frozen = rebind[FrozenEstimator[SVC[Label]]](estimator)
        _check_svc_response[Label=Label](frozen.estimator())
    elif E == NuSVC[Label]:
        ref model = rebind[NuSVC[Label]](estimator)
        if model.kernel == "precomputed" or model.kernel == "callable":
            raise Error("ValueError: calibration requires NuSVC feature input")
        if len(model.classes_) > 2 and model.decision_function_shape == "ovo":
            raise Error("ValueError: multiclass NuSVC calibration requires ovr scores")
    elif E == FrozenEstimator[NuSVC[Label]]:
        ref frozen = rebind[FrozenEstimator[NuSVC[Label]]](estimator)
        _check_svc_response[Label=Label](frozen.estimator())
    elif conforms_to(E, PipelineSteps):
        _check_svc_response[Label=Label](estimator._final_step())


trait CalibrationEstimator(BaseEstimator, Copyable, Deinitable):
    """Adapter for a classifier's preferred response and class ordering.

    response returns a matrix: one decision column for binary classification,
    otherwise one column per class. Probability responses always have all classes.
    fit accepts weights; adapters without weighted fitting must reject supplied
    weights. class_labels must be sorted numeric labels after fitting.
    """

    def fit(
        mut self, X: Array, y: Array, sample_weight: Optional[Array] = None
    ) raises:
        ...

    def response(self, X: Array) raises -> Array:
        ...

    def class_labels(self) raises -> Array:
        ...

    def uses_probabilities(self) -> Bool:
        ...

    def probability_sum_tolerance(self) -> Float64:
        """Return the absolute tolerance for a probability row to sum to one."""
        return 1e-8

    def is_frozen(self) -> Bool:
        return False

    def get_fit_request(self) -> Optional[SampleWeightRequest]:
        """Expose a base fit request when the adapter supports routing."""
        return None

    def get_fit_weight_requests(self) -> List[SampleWeightRequest]:
        """Expose the requests of all consumers in the base estimator."""
        var request = self.get_fit_request()
        if request:
            return [request.take()]
        return []

    def fit_with_routed_weights(
        mut self, X: Array, y: Array, metadata: Dict[String, Array],
    ) raises:
        self.fit(X, y, _resolve_fit_weight(self.get_fit_request(), metadata))


def _resolve_fit_weight(
    request: Optional[SampleWeightRequest], metadata: Dict[String, Array],
) raises -> Optional[Array]:
    if request:
        return request.value().route(metadata)
    return None


comptime MAX_INTEGRAL_LABEL = 9007199254740991


def validate_integral_labels(y: Array) raises:
    for i in range(y.size):
        var label = y[nm.Item(i)]
        if (
            not isfinite(label)
            or abs(label) > Float64(MAX_INTEGRAL_LABEL)
            or label != Float64(Int(label))
        ):
            raise Error(
                "ValueError: classification requires integral numeric"
                " labels"
            )


comptime _ClassReader[E: ClassifierMixin] = def(E) thin raises -> Array
comptime _Float32Array = nm.NDArray[DType.float32]


def _numeric_array_dtype[Target: Movable]() -> DType:
    comptime dtypes = (
        DType.bool, DType.int8, DType.int16, DType.int32, DType.int64,
        DType.uint8, DType.uint16, DType.uint32, DType.uint64,
        DType.float32, DType.float64,
    )
    comptime for i in range(len(dtypes)):
        comptime dtype = dtypes[i]
        comptime if Target == nm.NDArray[dtype]:
            return dtype
    return DType.int64


# Overload constraints need direct type comparisons to resolve associated targets.
comptime _IsNumericArray[Target: Movable] = (
    Target == nm.NDArray[DType.bool]
    or Target == nm.NDArray[DType.int8]
    or Target == nm.NDArray[DType.int16]
    or Target == nm.NDArray[DType.int32]
    or Target == nm.NDArray[DType.int64]
    or Target == nm.NDArray[DType.uint8]
    or Target == nm.NDArray[DType.uint16]
    or Target == nm.NDArray[DType.uint32]
    or Target == nm.NDArray[DType.uint64]
    or Target == nm.NDArray[DType.float32]
    or Target == nm.NDArray[DType.float64]
)


def _cast_calibration_array[source: DType, //, target: DType](
    values: nm.NDArray[source],
) raises -> nm.NDArray[target]:
    if values.ndim != 1 and values.ndim != 2:
        raise Error("ValueError: expected a calibration vector or matrix")
    if values.is_c_contiguous() or values.is_f_contiguous():
        return values.astype[target]()
    # NuMojo astype reads consecutive storage. Convert views by logical index.
    var result = nm.NDArray[target](values.shape)
    if values.ndim == 1:
        for i in range(values.size):
            result[nm.Item(i)] = values[nm.Item(i)].cast[target]()
    else:
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                result[nm.Item(i, j)] = values.item(i, j).cast[target]()
    return result^


def _calibration_response[R: Movable](var values: R) raises -> Array:
    comptime if R == Array:
        return rebind_var[Array](values^)
    else:
        comptime assert R == _Float32Array, (
            "Calibration requires Float32 or Float64 responses"
        )
        var floats = rebind_var[_Float32Array](values^)
        return _cast_calibration_array[target=DType.float64](floats)


struct ClassifierCalibrationAdapter[E: ClassifierMixin & Deinitable](
    CalibrationEstimator,
    CalibrationDisplayEstimator where conforms_to(E, ProbabilityPredictor),
):
    """Adapt a classifier with Float32 or Float64 features.

    Supply a reader that returns the fitted classifier's classes in column
    order. Prefer `adapt_classifier` for classifiers with a built-in reader.
    Copies share a read-only estimator snapshot. Mutations replace the snapshot.
    """
    comptime Params = Self.E.Params
    comptime _domain = NumericListTarget[Self.E.Target]
    comptime _array_label_dtype = (
        Self._domain.dtype if Self._domain.supported
        else _numeric_array_dtype[Self.E.Target]()
    )
    comptime _array_target = nm.NDArray[Self._array_label_dtype]
    comptime _string_target = conforms_to(Self.E, ClassifierClasses) and (
        Self.E.Target == StringTarget or Self.E.Target == List[String]
    )

    var _estimator: ArcPointer[Self.E]
    var _read_classes: Optional[_ClassReader[Self.E]]
    var _string_encoding: Optional[ArcPointer[StringEncoding]]
    var _numeric_domain: Optional[ArcPointer[NumericDomain[Self._array_label_dtype]]]
    var _name: String
    var _builtin_reader: Bool

    def __init__(
        out self,
        var estimator: Self.E,
        read_classes: _ClassReader[Self.E],
        var name: String,
    ):
        self = Self(estimator^, name^, _read_classes=read_classes)

    def __init__(
        out self,
        var estimator: Self.E,
        var name: String,
        *,
        _read_classes: Optional[_ClassReader[Self.E]],
    ):
        comptime assert Self.E.Input == Array or Self.E.Input == _Float32Array, (
            "Calibration requires Float32 or Float64 features"
        )
        comptime if not conforms_to(Self.E, FrozenEstimatorAPI):
            comptime assert (
                Self._domain.supported
                or Self.E.Target == Self._array_target
                or Self._string_target
            ), "Unsupported classifier target for calibration"
        comptime assert conforms_to(Self.E, DecisionFunction) or conforms_to(
            Self.E, ProbabilityPredictor
        ), "Calibration requires decision_function or predict_proba"
        self._estimator = ArcPointer(estimator^)
        self._read_classes = _read_classes
        self._string_encoding = None
        self._numeric_domain = None
        self._name = name^
        self._builtin_reader = False

    def estimator(self) -> ref[self._estimator] Self.E:
        return self._estimator[]

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._estimator[].get_params(deep)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params
    ) raises -> ref[self] Self:
        var estimator = self._copy_for_update()
        _ = estimator.set_params(params)
        self._estimator = ArcPointer(estimator^)
        return self

    def _copy_for_update(self) raises -> Self.E:
        comptime if conforms_to(Self.E, Copyable):
            return self._estimator[].copy()
        else:
            return clone(self._estimator[])

    def __sklearn_clone__(self) raises -> Self:
        var adapter = Self(
            clone(self._estimator[]), self._name.copy(), _read_classes=self._read_classes
        )
        adapter._builtin_reader = self._builtin_reader
        adapter._string_encoding = self._string_encoding.copy()
        adapter._numeric_domain = self._numeric_domain.copy()
        return adapter^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._estimator[].__sklearn_is_fitted__()

    def is_frozen(self) -> Bool:
        return conforms_to(Self.E, FrozenEstimatorAPI)

    def get_fit_request(self) -> Optional[SampleWeightRequest]:
        comptime if conforms_to(Self.E, WeightedSupervisedEstimator) and not conforms_to(
            Self.E, FrozenEstimatorAPI
        ):
            comptime if conforms_to(Self.E, FitScoreMetadataRequestProvider):
                var requests = self._estimator[].get_metadata_routing()
                return requests.fit.copy()
            elif conforms_to(Self.E, FitMetadataRequestProvider):
                return self._estimator[].get_metadata_routing()
            else:
                return SampleWeightRequest()
        return None

    def get_fit_weight_requests(self) -> List[SampleWeightRequest]:
        comptime if conforms_to(Self.E, FitWeightRouter) and not conforms_to(
            Self.E, FrozenEstimatorAPI
        ):
            return self._estimator[].get_fit_weight_requests()
        var request = self.get_fit_request()
        if request:
            return [request.take()]
        return []

    def fit_with_routed_weights(
        mut self, X: Array, y: Array, metadata: Dict[String, Array],
    ) raises:
        comptime if conforms_to(Self.E, FitWeightRouter) and not conforms_to(
            Self.E, FrozenEstimatorAPI
        ):
            self._fit_features(X, y, None, metadata)
        else:
            self.fit(X, y, _resolve_fit_weight(self.get_fit_request(), metadata))

    def fit(
        mut self, X: Array, y: Array, sample_weight: Optional[Array] = None
    ) raises:
        self._fit_features(X, y, sample_weight, {})

    def _fit_features(
        mut self, X: Array, y: Array, sample_weight: Optional[Array],
        metadata: Dict[String, Array],
    ) raises:
        comptime if conforms_to(Self.E, FrozenEstimatorAPI):
            check_is_fitted(self._estimator[])
        elif Self.E.Input == _Float32Array:
            var features = _cast_calibration_array[target=DType.float32](X)
            self._fit(rebind[Self.E.Input](features), y, sample_weight, metadata)
        else:
            self._fit(rebind[Self.E.Input](X), y, sample_weight, metadata)

    def _fit(
        mut self, X: Self.E.Input, y: Array, sample_weight: Optional[Array],
        metadata: Dict[String, Array],
    ) raises:
        if y.ndim != 1 or y.size == 0:
            raise Error("ValueError: expected a nonempty one-dimensional array")
        validate_integral_labels(y)
        var estimator = self._copy_for_update()
        comptime if Self._string_target:
            var codes = y.astype[DType.int64]()
            var encoding = self._require_string_encoding()
            var labels = encoding[].decode(codes)
            comptime if Self.E.Target == List[String]:
                var values = labels.values()
                Self._fit_target(
                    estimator, X, rebind[Self.E.Target](values), sample_weight, metadata,
                )
            else:
                Self._fit_target(
                    estimator, X, rebind[Self.E.Target](labels), sample_weight, metadata,
                )
        elif Self._domain.supported:
            var labels: List[Self._domain.Label]
            if self._numeric_domain:
                var decoded = self._numeric_domain.value()[].decode(y.astype[DType.int64]())
                labels = Self._list_from_array(decoded)
            else:
                labels = List[Self._domain.Label](capacity=y.size)
                for i in range(y.size):
                    var value = y[nm.Item(i)]
                    var label = Self._domain.from_array_label(value)
                    comptime if Self._domain.dtype == DType.float32:
                        if Self._domain.as_float64(label) != value:
                            raise Error("ValueError: label cannot be represented exactly as Float32")
                    labels.append(label)
            Self._fit_target(
                estimator, X, rebind[Self.E.Target](labels), sample_weight, metadata,
            )
        else:
            var labels: Self._array_target
            if self._numeric_domain:
                labels = self._numeric_domain.value()[].decode(y.astype[DType.int64]())
            else:
                labels = Self._array_target(y.shape)
                for i in range(y.size):
                    var value = y[nm.Item(i)]
                    var label: Scalar[Self._array_label_dtype]
                    comptime if Self._array_label_dtype == DType.bool:
                        if value != 0.0 and value != 1.0:
                            raise Error("ValueError: Boolean calibration labels must be 0 or 1")
                        label = value.cast[Self._array_label_dtype]()
                    elif Self._array_label_dtype.is_integral():
                        # Float64 targets were validated against the safe Int64 range.
                        label = value.cast[DType.int64]().cast[Self._array_label_dtype]()
                        if label.cast[DType.float64]() != value:
                            raise Error("ValueError: label is outside the classifier's integer dtype range")
                    else:
                        label = value.cast[Self._array_label_dtype]()
                        comptime if Self._array_label_dtype == DType.float32:
                            if label.cast[DType.float64]() != value:
                                raise Error("ValueError: label cannot be represented exactly as Float32")
                    labels[nm.Item(i)] = label
            Self._fit_target(
                estimator, X, rebind[Self.E.Target](labels), sample_weight, metadata,
            )
        self._estimator = ArcPointer(estimator^)

    @staticmethod
    def _list_from_array(values: Self._array_target) raises -> List[Self._domain.Label]:
        var labels = List[Self._domain.Label](capacity=values.size)
        for i in range(values.size):
            labels.append(Self._domain.from_array_label(values[nm.Item(i)]))
        return labels^

    @staticmethod
    def _list_as_array(labels: List[Self._domain.Label]) raises -> Self._array_target:
        var result = Self._array_target(nm.Shape(len(labels)))
        for i in range(len(labels)):
            comptime if Self.E.Target == List[Int]:
                result[nm.Item(i)] = Int64(rebind[Int](labels[i])).cast[Self._array_label_dtype]()
            else:
                result[nm.Item(i)] = rebind[Scalar[Self._array_label_dtype]](labels[i])
        return result^

    @staticmethod
    def _fit_target(
        mut estimator: Self.E,
        features: Self.E.Input,
        y: Self.E.Target,
        sample_weight: Optional[Array],
        metadata: Dict[String, Array],
    ) raises:
        comptime if conforms_to(Self.E, FitWeightRouter):
            if len(metadata) != 0:
                comptime if Self.E.FitMetadataWeight == Array:
                    estimator.fit_with_routed_weights(
                        features, y, rebind[Dict[String, Self.E.FitMetadataWeight]](metadata),
                    )
                else:
                    var routed = Dict[String, Self.E.FitMetadataWeight]()
                    for key in metadata:
                        ref weight = metadata[key]
                        comptime if Self.E.FitMetadataWeight == _Float32Array:
                            routed[key] = rebind_var[Self.E.FitMetadataWeight](
                                _cast_calibration_array[target=DType.float32](weight)
                            )
                        elif Self.E.FitMetadataWeight == List[Float64]:
                            routed[key] = rebind_var[Self.E.FitMetadataWeight](
                                Self._list_from_weights(weight)
                            )
                        else:
                            raise Error("ValueError: incompatible routed classifier weight type")
                    estimator.fit_with_routed_weights(features, y, routed)
                return
        if not sample_weight:
            _ = estimator.fit(features, y)
            return
        comptime if conforms_to(Self.E, WeightedSupervisedEstimator):
            ref weight = sample_weight.value()
            comptime if Self.E.SampleWeight == Array:
                _ = estimator.fit(
                    features, y, sample_weight=rebind[Self.E.SampleWeight](weight)
                )
            elif Self.E.SampleWeight == _Float32Array:
                var values = _cast_calibration_array[target=DType.float32](weight)
                _ = estimator.fit(
                    features, y, sample_weight=rebind[Self.E.SampleWeight](values)
                )
            else:
                comptime assert Self.E.SampleWeight == List[Float64], (
                    "Calibration requires Float32 or Float64 array or Float64 list sample weights"
                )
                var values = Self._list_from_weights(weight)
                _ = estimator.fit(
                    features, y, sample_weight=rebind[Self.E.SampleWeight](values)
                )
        else:
            raise Error("ValueError: classifier does not support weighted fitting")

    @staticmethod
    def _list_from_weights(weight: Array) raises -> List[Float64]:
        vector(weight)
        var values = List[Float64](capacity=weight.size)
        for i in range(weight.size):
            values.append(weight.item(i))
        return values^

    def class_labels(self) raises -> Array:
        check_is_fitted(self._estimator[])
        comptime if Self._string_target:
            _check_svc_response[Label=String](self._estimator[])
        elif Self._domain.supported:
            _check_svc_response[Label=Self._domain.Label](self._estimator[])
        if self._read_classes:
            return self._read_classes.value()(self._estimator[])
        comptime if Self._string_target:
            var labels: StringTarget
            comptime if Self.E.Target == List[String]:
                var classes = rebind_var[List[String]](self._estimator[].get_classes())
                labels = StringTarget(classes)
            else:
                labels = rebind_var[StringTarget](self._estimator[].get_classes())
            var encoding = self._require_string_encoding()
            return encoding[].encode(labels).astype[DType.float64]()
        comptime if conforms_to(Self.E, ClassifierClasses):
            if self._numeric_domain:
                ref domain = self._numeric_domain.value()[]
                comptime if Self._domain.supported:
                    var classes = rebind_var[List[Self._domain.Label]](
                        self._estimator[].get_classes()
                    )
                    var labels = Self._list_as_array(classes)
                    return domain.encode(labels).astype[DType.float64]()
                elif Self.E.Target == Self._array_target:
                    var labels = rebind_var[Self._array_target](self._estimator[].get_classes())
                    if labels.ndim != 1:
                        raise Error("ValueError: expected a one-dimensional array of classes")
                    return domain.encode(labels).astype[DType.float64]()
        raise Error("ValueError: calibration requires a classifier class reader")

    def _require_string_encoding(self) raises -> ArcPointer[StringEncoding]:
        if not self._string_encoding:
            raise Error("ValueError: fit the string classifier through CalibratedStringClassifierCV")
        return self._string_encoding.value().copy()

    def uses_probabilities(self) -> Bool:
        return not conforms_to(Self.E, DecisionFunction)

    def probability_sum_tolerance(self) -> Float64:
        comptime if conforms_to(Self.E, ProbabilityPredictor):
            comptime if Self.E.Probabilities == _Float32Array:
                # The Float32 row was normalized before widening. Match the
                # row-sum tolerance used to recognize probabilities in logits().
                return 1.001e-5
        return 1e-8

    def response(self, X: Array) raises -> Array:
        comptime if conforms_to(Self.E, DecisionFunction):
            var scores: Array
            comptime if Self.E.Input == _Float32Array:
                var features = _cast_calibration_array[target=DType.float32](X)
                scores = _calibration_response(
                    self._estimator[].decision_function(rebind[Self.E.Input](features))
                )
            else:
                scores = _calibration_response(
                    self._estimator[].decision_function(rebind[Self.E.Input](X))
                )
            if scores.ndim == 1:
                return scores.reshape(nm.Shape(scores.size, 1))
            return scores^
        elif conforms_to(Self.E, ProbabilityPredictor):
            return self.calibration_probabilities(X)
        else:
            comptime assert False, "Calibration requires decision_function or predict_proba"

    def calibration_probabilities(
        self, X: Array
    ) raises -> Array where conforms_to(Self.E, ProbabilityPredictor):
        comptime if Self.E.Input == _Float32Array:
            var features = _cast_calibration_array[target=DType.float32](X)
            return _calibration_response(
                self._estimator[].predict_proba(rebind[Self.E.Input](features))
            )
        else:
            return _calibration_response(
                self._estimator[].predict_proba(rebind[Self.E.Input](X))
            )

    def display_name(self) -> String:
        return self._name.copy()


def _linear_svc_classes[Label: Copyable & Comparable & Deinitable](
    model: LinearSVC[Label],
) raises -> Array:
    comptime Domain = NumericListTarget[List[Label]]
    comptime assert Domain.supported, "Calibration requires numeric LinearSVC labels"
    var result = Array(nm.Shape(len(model.classes_)))
    for i in range(result.size):
        result[nm.Item(i)] = Domain.as_float64(
            rebind[Domain.Label](model.classes_[i])
        )
    validate_integral_labels(result)
    return result^


def _adapt_linear_svc[Label: Copyable & Comparable & Deinitable](
    var estimator: LinearSVC[Label],
) -> ClassifierCalibrationAdapter[LinearSVC[Label]]:
    var adapter = ClassifierCalibrationAdapter(
        estimator^, _linear_svc_classes[Label], "LinearSVC"
    )
    adapter._builtin_reader = True
    return adapter^
