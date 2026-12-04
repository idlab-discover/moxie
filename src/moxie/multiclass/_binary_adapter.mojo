"""Dense binary target bridge for classifier components."""

import numojo as nm
from std.iter import downcast
from moxie.utils._classifier_targets import NumericListTarget
from moxie.utils.multiclass import StringTarget
from moxie.base import (
    ClassifierClasses,
    ClassifierMixin,
    DecisionFunction,
    IncrementalClassifier,
    LogProbabilityPredictor,
    NumericClassifierClasses,
    ProbabilityAvailability,
    ProbabilityPredictor,
    WeightedIncrementalClassifier,
    WeightedSupervisedEstimator,
    clone,
)
from moxie.multiclass._contracts import PairwiseInput, pairwise_input
from moxie.dummy import Label as DummyLabel
from moxie.metadata_routing import (
    FitScoreMetadataRequest,
    FitScoreMetadataRequestProvider,
    FitWeightRouter,
    PartialFitMetadataRequestProvider,
    SampleWeightRequest,
)


struct BinaryAdapter[E: ClassifierMixin & Copyable & Deinitable](
    ClassifierMixin,
    ClassifierClasses where conforms_to(E, ClassifierClasses),
    NumericClassifierClasses where conforms_to(E, ClassifierClasses),
    Copyable,
    Movable,
    PairwiseInput,
    WeightedSupervisedEstimator where conforms_to(E, WeightedSupervisedEstimator),
    FitScoreMetadataRequestProvider where conforms_to(E, FitScoreMetadataRequestProvider),
    FitWeightRouter where conforms_to(E, FitWeightRouter),
    IncrementalClassifier where conforms_to(E, IncrementalClassifier),
    WeightedIncrementalClassifier where conforms_to(E, WeightedIncrementalClassifier),
    PartialFitMetadataRequestProvider where conforms_to(E, PartialFitMetadataRequestProvider),
    DecisionFunction where conforms_to(E, DecisionFunction),
    ProbabilityPredictor where conforms_to(E, ProbabilityPredictor),
    ProbabilityAvailability where conforms_to(E, ProbabilityAvailability),
    LogProbabilityPredictor where conforms_to(E, LogProbabilityPredictor),
):
    """Adapt rank-one Int64 binary codes to the classifier's native labels.

    Use codes 0/1 for class indicators or -1/+1 for signed margins. Input
    features, sample weights, decisions and probabilities use the component's
    native types. Boolean and unsigned integer targets require 0/1 codes.
    The component is available as `estimator`.
    """

    comptime Params = Self.E.Params
    comptime Input = Self.E.Input
    comptime Target = nm.NDArray[DType.int64]
    comptime Prediction = Self.Target
    comptime Classes = Self.Target
    comptime ClassLabelDType = DType.int64
    comptime SampleWeight = Self.E.SampleWeight
    comptime FitMetadataWeight = downcast[
        Self.E.FitMetadataWeight if conforms_to(Self.E, FitWeightRouter) else NoneType,
        Copyable & Deinitable,
    ]
    comptime PartialFitWeight where conforms_to(Self.E, WeightedIncrementalClassifier) = Self.E.PartialFitWeight
    comptime Decision where conforms_to(Self.E, DecisionFunction) = Self.E.Decision
    comptime Probabilities where conforms_to(Self.E, ProbabilityPredictor) = Self.E.Probabilities

    comptime _domain = NumericListTarget[Self.E.Target]
    comptime _list_int_dtype = (
        DType.int8 if Self.E.Target == List[Int8] else
        DType.int16 if Self.E.Target == List[Int16] else
        DType.uint8 if Self.E.Target == List[UInt8] else
        DType.uint16 if Self.E.Target == List[UInt16] else
        DType.uint32 if Self.E.Target == List[UInt32] else
        DType.uint64 if Self.E.Target == List[UInt64] else DType.int32
    )
    comptime _uses_list_int = Self.E.Target == List[Scalar[Self._list_int_dtype]]
    comptime _uses_dummy_labels = Self.E.Target == List[DummyLabel]
    comptime _uses_string_target = Self.E.Target == StringTarget
    comptime _uses_string_labels = Self._uses_string_target or Self.E.Target == List[String]
    comptime _array_dtype = (
        DType.bool if Self.E.Target == nm.NDArray[DType.bool] else
        DType.int8 if Self.E.Target == nm.NDArray[DType.int8] else
        DType.int16 if Self.E.Target == nm.NDArray[DType.int16] else
        DType.int32 if Self.E.Target == nm.NDArray[DType.int32] else
        DType.int64 if Self.E.Target == nm.NDArray[DType.int64] else
        DType.uint8 if Self.E.Target == nm.NDArray[DType.uint8] else
        DType.uint16 if Self.E.Target == nm.NDArray[DType.uint16] else
        DType.uint32 if Self.E.Target == nm.NDArray[DType.uint32] else
        DType.uint64 if Self.E.Target == nm.NDArray[DType.uint64] else
        DType.float32 if Self.E.Target == nm.NDArray[DType.float32] else DType.float64
    )
    comptime _uses_scalar_bool = Self.E.Target == List[Scalar[DType.bool]]
    comptime _uses_bool = (
        Self.E.Target == List[Bool] or Self._uses_scalar_bool or Self._array_dtype == DType.bool
    )
    comptime _unsigned_dtypes = (
        DType.uint8, DType.uint16, DType.uint32, DType.uint64,
    )
    comptime _uses_unsigned = (
        Self._array_dtype in Self._unsigned_dtypes or Self._list_int_dtype in Self._unsigned_dtypes
    )
    comptime _uses_numeric_array = Self.E.Target == nm.NDArray[Self._array_dtype]
    comptime _label = (
        DummyLabel if Self._uses_dummy_labels else
        String if Self._uses_string_labels else
        Scalar[DType.bool] if Self._uses_scalar_bool else
        Bool if Self._uses_bool else
        Scalar[Self._list_int_dtype] if Self._uses_list_int else Self._domain.Label
    )

    comptime _NativeTarget = (
        nm.NDArray[Self._array_dtype] if Self._uses_numeric_array else
        StringTarget if Self._uses_string_target else List[Self._label]
    )

    var estimator: Self.E

    def __init__(out self, var estimator: Self.E):
        comptime assert (
            Self._domain.supported or Self._uses_list_int or Self._uses_bool
            or Self._uses_dummy_labels or Self._uses_string_labels or Self._uses_numeric_array
        ), (
            "BinaryAdapter requires a List of Bool, Scalar[DType.bool], Int, signed or unsigned "
            "8–64-bit integers, Float32, Float64, String, or moxie.dummy.Label, a StringTarget, "
            "or NDArray targets with Boolean, 8–64-bit integer, Float32, or Float64 labels"
        )
        comptime assert Self.E.Prediction == Self.E.Target, (
            "BinaryAdapter requires prediction and target types to match"
        )
        self.estimator = estimator^

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.estimator.get_params(deep=deep)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _ = self.estimator.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(clone(self.estimator))

    def __sklearn_is_fitted__(self) -> Bool:
        return self.estimator.__sklearn_is_fitted__()

    def pairwise_input(self) -> Bool:
        return pairwise_input(self.estimator)

    @staticmethod
    def _native_target(y: Self.Target) raises -> Self._NativeTarget:
        if y.ndim != 1:
            raise Error("ValueError: binary codes must be a rank-one array")
        comptime if Self._uses_numeric_array:
            var labels = nm.NDArray[Self._array_dtype](y.shape)
            var signed = False
            var zero = False
            for i in range(y.size):
                var code = y[nm.Item(i)]
                Self._check_input_code(code, signed, zero)
                labels[nm.Item(i)] = code.cast[Self._array_dtype]()
            return rebind_var[Self._NativeTarget](labels^)
        else:
            return Self._native_list_target(y)

    @staticmethod
    def _check_input_code(code: Int64, mut signed: Bool, mut zero: Bool) raises:
        comptime if Self._uses_bool or Self._uses_unsigned:
            if code != 0 and code != 1:
                comptime if Self._uses_bool:
                    raise Error("ValueError: Boolean component targets require binary codes 0/1")
                else:
                    raise Error("ValueError: unsigned component targets require binary codes 0/1")
        else:
            signed = signed or code == -1
            zero = zero or code == 0
            if code < -1 or code > 1 or (signed and zero):
                raise Error("ValueError: expected binary codes 0/1 or -1/+1")

    @staticmethod
    def _native_list_target(y: Self.Target) raises -> Self._NativeTarget:
        var labels = List[Self._label](capacity=y.size)
        var signed = False
        var zero = False
        for i in range(y.size):
            var code = y[nm.Item(i)]
            Self._check_input_code(code, signed, zero)
            comptime if Self._uses_dummy_labels:
                labels.append(rebind_var[Self._label](DummyLabel(Int(code))))
            elif Self._uses_string_labels:
                labels.append(rebind_var[Self._label](String(Int(code))))
            elif Self._uses_scalar_bool:
                labels.append(rebind_var[Self._label](Scalar[DType.bool](code == 1)))
            elif Self._uses_bool:
                labels.append(rebind_var[Self._label](code == 1))
            elif Self._uses_list_int:
                labels.append(rebind_var[Self._label](code.cast[Self._list_int_dtype]()))
            else:
                labels.append(rebind_var[Self._label](Self._domain.from_array_label(code)))
        comptime if Self._uses_string_target:
            return rebind_var[Self._NativeTarget](StringTarget(rebind[List[String]](labels)))
        else:
            return rebind_var[Self._NativeTarget](labels^)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        var labels = Self._native_target(y)
        _ = self.estimator.fit(X, rebind[Self.E.Target](labels))
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedSupervisedEstimator):
        var labels = Self._native_target(y)
        _ = self.estimator.fit(X, rebind[Self.E.Target](labels), sample_weight=sample_weight)
        return self

    def get_metadata_routing(self) -> FitScoreMetadataRequest where conforms_to(
        Self.E, FitScoreMetadataRequestProvider
    ):
        return self.estimator.get_metadata_routing()

    def get_fit_weight_requests(self) -> List[SampleWeightRequest] where conforms_to(
        Self.E, FitWeightRouter
    ):
        return self.estimator.get_fit_weight_requests()

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises where conforms_to(Self.E, FitWeightRouter):
        var labels = Self._native_target(y)
        self.estimator.fit_with_routed_weights(
            X, rebind[Self.E.Target](labels),
            rebind[Dict[String, Self.E.FitMetadataWeight]](metadata),
        )

    def get_partial_fit_request(self) -> SampleWeightRequest where conforms_to(
        Self.E, PartialFitMetadataRequestProvider
    ):
        return self.estimator.get_partial_fit_request()

    @staticmethod
    def _native_classes(classes: Optional[Self.Classes]) raises -> Optional[Self._NativeTarget] where conforms_to(
        Self.E, IncrementalClassifier
    ):
        comptime assert Self.E.Classes == Self.E.Target, (
            "BinaryAdapter requires incremental class declarations to use the native target type"
        )
        if classes:
            return Self._native_target(classes.value())
        return None

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
    ) raises -> ref[self] Self where conforms_to(Self.E, IncrementalClassifier):
        """Convert batch labels and the optional class declaration to native targets."""
        var labels = Self._native_target(y)
        var native_classes = Self._native_classes(classes)
        _ = self.estimator.partial_fit(
            X, rebind[Self.E.Target](labels), rebind[Optional[Self.E.Classes]](native_classes),
        )
        return self

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *,
        ref[weight_origin] sample_weight: Self.PartialFitWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedIncrementalClassifier):
        """Convert binary labels and forward the component's native weights."""
        var labels = Self._native_target(y)
        var native_classes = Self._native_classes(classes)
        _ = self.estimator.partial_fit(
            X, rebind[Self.E.Target](labels), rebind[Optional[Self.E.Classes]](native_classes),
            sample_weight=sample_weight,
        )
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        var labels = rebind_var[Self._NativeTarget](self.estimator.predict(X))
        return Self._binary_codes(labels)

    def get_classes(self) raises -> Self.Target where conforms_to(Self.E, ClassifierClasses):
        """Return owned binary codes in the component's fitted class order."""
        var labels = rebind_var[Self._NativeTarget](self.estimator.get_classes())
        return Self._binary_codes(labels)

    @staticmethod
    def _binary_codes(labels: Self._NativeTarget) raises -> Self.Target:
        comptime if Self._uses_string_target:
            ref target = rebind[StringTarget](labels)
            if target.rank() != 1:
                raise Error("ValueError: component string labels must be rank one")
            var codes = Self.Target(nm.Shape(target.rows()))
            for i in range(target.rows()):
                codes[nm.Item(i)] = Self._string_code(target.get(i))
            return codes^
        elif Self._uses_numeric_array:
            ref target = rebind[nm.NDArray[Self._array_dtype]](labels)
            if target.ndim != 1:
                raise Error("ValueError: component numeric labels must be rank one")
            var codes = Self.Target(target.shape)
            for i in range(target.size):
                codes[nm.Item(i)] = Self._numeric_code(Float64(target[nm.Item(i)]))
            return codes^
        else:
            return Self._list_binary_codes(rebind[List[Self._label]](labels))

    @staticmethod
    def _list_binary_codes(labels: List[Self._label]) raises -> Self.Target:
        var result = Self.Target(nm.Shape(len(labels)))
        for i in range(len(labels)):
            var code: Float64
            comptime if Self._uses_dummy_labels:
                ref label = rebind[DummyLabel](labels[i])
                if label.kind != 0:
                    raise Error("ValueError: component returned a non-integer label")
                code = Float64(label.integer)
            elif Self._uses_string_labels:
                result[nm.Item(i)] = Self._string_code(rebind[String](labels[i]))
                continue
            elif Self._uses_scalar_bool:
                result[nm.Item(i)] = 1 if Bool(rebind[Scalar[DType.bool]](labels[i])) else 0
                continue
            elif Self._uses_bool:
                result[nm.Item(i)] = 1 if rebind[Bool](labels[i]) else 0
                continue
            elif Self._uses_list_int:
                code = rebind[Scalar[Self._list_int_dtype]](labels[i]).cast[DType.float64]()
            else:
                code = Self._domain.as_float64(rebind[Self._domain.Label](labels[i]))
            result[nm.Item(i)] = Self._numeric_code(code)
        return result^

    @staticmethod
    def _numeric_code(code: Float64) raises -> Int64:
        if code != -1 and code != 0 and code != 1:
            raise Error("ValueError: component returned a value outside the binary codes")
        return code.cast[DType.int64]()

    @staticmethod
    def _string_code(label: String) raises -> Int64:
        if label == "-1":
            return -1
        if label == "0":
            return 0
        if label == "1":
            return 1
        raise Error("ValueError: component returned a value outside the binary codes")

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        var labels = Self._native_target(y)
        return self.estimator.score(X, rebind[Self.E.Target](labels), sample_weight)

    def decision_function(self, X: Self.Input) raises -> Self.Decision where conforms_to(Self.E, DecisionFunction):
        return self.estimator.decision_function(X)

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.E, ProbabilityPredictor):
        return self.estimator.predict_proba(X)

    def has_predict_proba(self) raises -> Bool where conforms_to(Self.E, ProbabilityAvailability):
        return self.estimator.has_predict_proba()

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.E, LogProbabilityPredictor):
        return self.estimator.predict_log_proba(X)
