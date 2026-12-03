"""Adapt native classifiers with ordered classes for self-training."""

from std.iter import downcast
from numojo import Item, NDArray, Shape
from moxie.utils.multiclass import StringTarget
from moxie.utils.validation import not_fitted_error
from moxie._multiclass_contracts import pairwise_input
from moxie.base import (
    ClassifierClasses,
    DecisionFunction,
    LogProbabilityPredictor,
    NumericClassifierClasses,
    Predictor,
    ProbabilityAvailability,
    ProbabilityPredictor,
    SupervisedEstimator,
    SupervisedScorer,
)
from moxie.metadata_routing import FitScoreMetadataRequestProvider, SampleWeightRequest
from ._contracts import (
    ProbabilisticEstimatorAdapter,
    ScoringEstimatorAdapter,
    DirectScoreWeightEstimatorAdapter,
    ScoreWeightEstimatorAdapter,
    score_weight_list,
)
from ._self_training import (
    DecisionEstimatorAdapter,
    LogProbabilityEstimatorAdapter,
    PredictingEstimatorAdapter,
    _SelfTrainingLogProbability,
    _SelfTrainingProbability,
)


def _label_array(labels: List[Int]) raises -> NDArray[DType.int64]:
    var values = NDArray[DType.int64](Shape(len(labels)))
    for i in range(len(labels)):
        values.unsafe_set(i, Int64(labels[i]))
    return values^


def _label_list(values: NDArray[DType.int64]) raises -> List[Int]:
    if values.ndim != 1:
        raise Error("ValueError: classifier labels must be a vector")
    var labels = List[Int](capacity=values.size)
    for i in range(values.size):
        labels.append(Int(values[Item(i)]))
    return labels^


comptime _ClassReader[E: SupervisedEstimator] = def(E) thin raises -> E.Target
comptime _ProbabilityReader[E: SupervisedEstimator, dtype: DType] = (
    def(E, E.Input) thin raises -> NDArray[dtype]
)
comptime _AvailabilityCheck[E: SupervisedEstimator] = def(E) thin raises -> Bool
comptime _ProbabilityThreshold[E: SupervisedEstimator] = def(E, Float64) thin -> Float64


struct ClassifierAdapter[
    E: SupervisedEstimator & Copyable & Deinitable,
    L: Copyable & Equatable & Deinitable = (
        String if E.Target == List[Optional[String]] or E.Target == List[String] or E.Target == StringTarget else (
            Bool if E.Target == NDArray[DType.bool] else Int
        )
    ),
    probability_dtype: DType = DType.float64,
    tagged_targets: Bool = False,
    array_label_dtype: DType = DType.bool,
](
    ProbabilisticEstimatorAdapter,
    PredictingEstimatorAdapter where conforms_to(E, Predictor),
    ScoringEstimatorAdapter where conforms_to(E, SupervisedScorer),
    DirectScoreWeightEstimatorAdapter where conforms_to(E, SupervisedScorer),
    ScoreWeightEstimatorAdapter where conforms_to(E, SupervisedScorer & FitScoreMetadataRequestProvider),
    LogProbabilityEstimatorAdapter where (
        conforms_to(E, _SelfTrainingLogProbability) or conforms_to(E, LogProbabilityPredictor)
    ),
    DecisionEstimatorAdapter where conforms_to(E, DecisionFunction),
):
    """Use native class labels and dense Float32/Float64 probabilities."""

    comptime dtype = (
        DType.float32 if Self.E.Input == NDArray[DType.float32] else DType.float64
    )
    comptime Input = Self.E.Input
    comptime Label = Self.L
    comptime _declared_label_dtype = (
        Self.array_label_dtype if Self.array_label_dtype != DType.bool else (
            downcast[Self.E, NumericClassifierClasses].ClassLabelDType
            if conforms_to(Self.E, NumericClassifierClasses) else DType.bool
        )
    )
    comptime _typed_integral_labels = (
        Self._declared_label_dtype.is_integral()
        and Self.Label == Scalar[Self._declared_label_dtype]
    )
    # Resolve explicit tagged targets and known label types before comparing scalar aliases.
    comptime uses_integer_sentinel = (
        False if Self.tagged_targets else (
            False if Self.Label == String or Self._declared_label_dtype.is_floating_point() else (
                True if Self.E.Target == List[Int] else (
                    False if Self._typed_integral_labels else Self.Label == Int
                )
            )
        )
    )
    comptime _NativeWeight = (
        downcast[Self.E, SupervisedScorer].SampleWeight
        if conforms_to(Self.E, SupervisedScorer) else NoneType
    )
    comptime _Weight = (
        List[Float64] if Self._NativeWeight == List[Float64] else (
            NDArray[DType.float64] if Self._NativeWeight == NDArray[DType.float64]
            else NDArray[Self.dtype]
        )
    )
    comptime _LabelDType = (
        DType.bool if Self.Label == Bool else (
            Self._declared_label_dtype if Self._typed_integral_labels else (
                DType.float32 if Self.Label == Float32 else (
                    DType.float64 if Self.Label == Float64 else DType.int64
                )
            )
        )
    )
    comptime _ArrayTarget = NDArray[Self._LabelDType]
    comptime _ArrayLabel = (
        Self.Label == Int or Self.Label == Bool or Self.Label == Float32 or Self.Label == Float64
        or Self._typed_integral_labels
    )
    comptime _ConvertedTarget = (
        StringTarget if Self.E.Target == StringTarget else (
            List[Optional[Self.Label]] if Self.E.Target == List[Optional[Self.Label]]
            else Self._ArrayTarget
        )
    )

    var estimator: Self.E
    var _read_classes: _ClassReader[Self.E]
    var _read_probabilities: _ProbabilityReader[Self.E, Self.probability_dtype]
    var _check_probabilities: _AvailabilityCheck[Self.E]
    var _check_log_probabilities: _AvailabilityCheck[Self.E]
    var _probability_threshold: _ProbabilityThreshold[Self.E]

    def __init__(
        out self, var estimator: Self.E, *,
        has_predict_log_proba: _AvailabilityCheck[Self.E] = Self._native_log_probability_check,
    ) where Self.probability_dtype == DType.float64 and conforms_to(
        Self.E, ClassifierClasses & ProbabilityPredictor
    ):
        self = Self(
            estimator^, Self._ordered_classes,
            has_predict_log_proba=has_predict_log_proba,
        )

    def __init__(
        out self, var estimator: Self.E, *,
        has_predict_log_proba: _AvailabilityCheck[Self.E] = Self._native_log_probability_check,
    ) where Self.probability_dtype == DType.float64 and (
        conforms_to(Self.E, _SelfTrainingProbability)
        and not conforms_to(Self.E, ClassifierClasses & ProbabilityPredictor)
    ):
        self = Self._from_self_training(estimator^, has_predict_log_proba)

    @staticmethod
    def _from_self_training(
        var estimator: Self.E,
        has_predict_log_proba: _AvailabilityCheck[Self.E],
    ) -> Self where Self.probability_dtype == DType.float64 and conforms_to(
        Self.E, _SelfTrainingProbability
    ):
        var adapter = Self(
            estimator^, Self._self_training_classes, Self._self_training_probabilities,
            has_predict_proba=Self._native_probability_check,
            has_predict_log_proba=has_predict_log_proba,
        )
        adapter._probability_threshold = Self._self_training_threshold
        return adapter^

    def __init__(
        out self, var estimator: Self.E, read_classes: _ClassReader[Self.E], *,
        has_predict_log_proba: _AvailabilityCheck[Self.E] = Self._native_log_probability_check,
    ) where Self.probability_dtype == DType.float64 and conforms_to(
        Self.E, ProbabilityPredictor
    ):
        self = Self(
            estimator^, read_classes, Self._native_probabilities,
            has_predict_proba=Self._native_probability_check,
            has_predict_log_proba=has_predict_log_proba,
        )
        comptime if conforms_to(Self.E, _SelfTrainingProbability):
            self._probability_threshold = Self._self_training_threshold
        elif (
            Self.E.Probabilities == NDArray[DType.float32]
            or Self.E.Probabilities == List[NDArray[DType.float32]]
        ):
            self._probability_threshold = Self._float32_threshold

    def __init__(
        out self,
        var estimator: Self.E,
        read_classes: _ClassReader[Self.E],
        read_probabilities: _ProbabilityReader[Self.E, Self.probability_dtype],
        *,
        has_predict_proba: _AvailabilityCheck[Self.E] = Self._always_available,
        has_predict_log_proba: _AvailabilityCheck[Self.E] = Self._native_log_probability_check,
    ):
        comptime assert (
            Self.probability_dtype == DType.float32 or Self.probability_dtype == DType.float64
        ), "expected Float32 or Float64 dense probabilities"
        comptime assert (
            Self.Input == NDArray[DType.float32] or Self.Input == NDArray[DType.float64]
        ), "expected Float32 or Float64 dense features"
        comptime assert (
            Self.E.Target == List[Self.Label]
            or Self.E.Target == List[Optional[Self.Label]]
            or (Self._ArrayLabel and Self.E.Target == Self._ArrayTarget)
            or (Self.Label == String and Self.E.Target == StringTarget)
        ), "expected a label list, a tagged label list, a supported label array, or a StringTarget"
        comptime if conforms_to(Self.E, SupervisedScorer):
            comptime assert (
                Self._NativeWeight == Self._Weight
            ), "expected dense sample weights or List[Float64]"
        self.estimator = estimator^
        self._read_classes = read_classes
        self._read_probabilities = read_probabilities
        self._check_probabilities = has_predict_proba
        self._check_log_probabilities = has_predict_log_proba
        comptime if Self.probability_dtype == DType.float32:
            self._probability_threshold = Self._float32_threshold
        else:
            self._probability_threshold = Self._float64_threshold

    @staticmethod
    def _ordered_classes(
        model: Self.E
    ) raises -> Self.E.Target where conforms_to(Self.E, ClassifierClasses):
        return model.get_classes()

    @staticmethod
    def _self_training_classes(
        model: Self.E
    ) raises -> Self.E.Target where conforms_to(Self.E, _SelfTrainingProbability):
        return model.get_classes()

    def clone_unfitted(self) raises -> Self:
        var cloned = Self(
            self.estimator.__sklearn_clone__(),
            self._read_classes,
            self._read_probabilities,
            has_predict_proba=self._check_probabilities,
            has_predict_log_proba=self._check_log_probabilities,
        )
        cloned._probability_threshold = self._probability_threshold
        return cloned^

    @staticmethod
    def _converted_target(y: List[Self.Label]) raises -> Self._ConvertedTarget:
        comptime if Self.E.Target == StringTarget:
            return rebind_var[Self._ConvertedTarget](StringTarget(rebind[List[String]](y)))
        elif Self.E.Target == List[Optional[Self.Label]]:
            var labels = List[Optional[Self.Label]](capacity=len(y))
            for label in y:
                labels.append(Optional(label.copy()))
            return rebind_var[Self._ConvertedTarget](labels^)
        elif Self.Label == Int and not Self._typed_integral_labels:
            return rebind_var[Self._ConvertedTarget](_label_array(rebind[List[Int]](y)))
        else:
            var values = Self._ArrayTarget(Shape(len(y)))
            for i in range(len(y)):
                comptime if Self.Label == Bool:
                    var label = Scalar[DType.bool](rebind[Bool](y[i]))
                    values.unsafe_set(i, rebind_var[Scalar[Self._LabelDType]](label))
                else:
                    values.unsafe_set(i, rebind[Scalar[Self._LabelDType]](y[i]))
            return rebind_var[Self._ConvertedTarget](values^)

    def fit(mut self, X: Self.Input, y: List[Self.Label]) raises:
        if pairwise_input(self.estimator):
            raise Error("ValueError: self-training requires feature rows, not precomputed pairwise input")
        comptime if Self.E.Target == List[Self.Label]:
            _ = self.estimator.fit(X, rebind[Self.E.Target](y))
        else:
            var target = Self._converted_target(y)
            _ = self.estimator.fit(X, rebind[Self.E.Target](target))

    @staticmethod
    def _labels[T: Movable](var values: T) raises -> List[Self.Label]:
        comptime assert (
            T == List[Self.Label]
            or T == List[Optional[Self.Label]]
            or (Self._ArrayLabel and T == Self._ArrayTarget)
            or (Self.Label == String and T == StringTarget)
        ), "expected a label list, a tagged label list, a supported label array, or a StringTarget"
        comptime if T == List[Self.Label]:
            return rebind_var[List[Self.Label]](values^)
        elif T == List[Optional[Self.Label]]:
            var tagged = rebind_var[List[Optional[Self.Label]]](values^)
            var labels = List[Self.Label](capacity=len(tagged))
            for label in tagged:
                if not label:
                    raise Error("ValueError: classifier labels cannot be missing")
                labels.append(label.value().copy())
            return labels^
        elif T == StringTarget:
            var labels = rebind_var[StringTarget](values^)
            if labels.rank() != 1:
                raise Error("ValueError: classifier labels must be a vector")
            return rebind_var[List[Self.Label]](labels.values())
        elif Self.Label == Int and not Self._typed_integral_labels:
            var labels = rebind_var[NDArray[DType.int64]](values^)
            return rebind_var[List[Self.Label]](_label_list(labels))
        else:
            var array = rebind_var[Self._ArrayTarget](values^)
            if array.ndim != 1:
                raise Error("ValueError: classifier labels must be a vector")
            var labels = List[Self.Label](capacity=array.size)
            for i in range(array.size):
                var label = array[Item(i)]
                comptime if Self.Label == Bool:
                    labels.append(rebind_var[Self.Label](Bool(rebind[Scalar[DType.bool]](label))))
                else:
                    labels.append(rebind_var[Self.Label](label))
            return labels^

    def classes(self) raises -> List[Self.Label]:
        if not self.estimator.__sklearn_is_fitted__():
            raise not_fitted_error[Self.E]()
        return Self._labels(self._read_classes(self.estimator))

    def predict(
        self, X: Self.Input
    ) raises -> List[Self.Label] where conforms_to(Self.E, Predictor):
        return Self._labels(self.estimator.predict(X))

    @staticmethod
    def _widen_float32(values: NDArray[DType.float32]) raises -> NDArray[DType.float64]:
        if values.size > 0 and not (
            values.is_c_contiguous() or values.is_f_contiguous()
        ):
            # NuMojo's dtype cast reads consecutive elements.
            return values.contiguous().astype[DType.float64]()
        return values.astype[DType.float64]()

    @staticmethod
    def _response[T: Movable](var values: T) raises -> NDArray[DType.float64]:
        comptime assert (
            T == NDArray[DType.float64] or T == NDArray[DType.float32]
        ), "expected Float32 or Float64 dense classifier responses"
        comptime if T == NDArray[DType.float64]:
            return rebind_var[NDArray[DType.float64]](values^)
        else:
            var response = rebind_var[NDArray[DType.float32]](values^)
            return Self._widen_float32(response)

    def has_predict_proba(self) raises -> Bool:
        return self._check_probabilities(self.estimator)

    @staticmethod
    def _always_available(model: Self.E) -> Bool:
        return True

    @staticmethod
    def _native_probability_check(model: Self.E) raises -> Bool:
        comptime if conforms_to(Self.E, _SelfTrainingProbability):
            return model.has_predict_proba()
        comptime if conforms_to(Self.E, ProbabilityAvailability):
            return model.has_predict_proba()
        return True

    def predict_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        return Self._response(self._read_probabilities(self.estimator, X))

    def probability_threshold(self, threshold: Float64) -> Float64:
        return self._probability_threshold(self.estimator, threshold)

    @staticmethod
    def _float32_threshold(model: Self.E, threshold: Float64) -> Float64:
        return Float64(Float32(threshold))

    @staticmethod
    def _float64_threshold(model: Self.E, threshold: Float64) -> Float64:
        return threshold

    @staticmethod
    def _self_training_threshold(
        model: Self.E, threshold: Float64,
    ) -> Float64 where conforms_to(Self.E, _SelfTrainingProbability):
        return model._probability_threshold(threshold)

    @staticmethod
    def _probability_response[T: Movable](var values: T) raises -> NDArray[DType.float64]:
        comptime if T == List[NDArray[DType.float32]]:
            return Self._single_probability_matrix(
                rebind_var[List[NDArray[DType.float32]]](values^)
            )
        elif T == List[NDArray[DType.float64]]:
            return Self._single_probability_matrix(
                rebind_var[List[NDArray[DType.float64]]](values^)
            )
        else:
            return Self._response(values^)

    @staticmethod
    def _single_probability_matrix[dtype: DType](
        var outputs: List[NDArray[dtype]],
    ) raises -> NDArray[DType.float64]:
        if len(outputs) != 1:
            raise Error("ValueError: self-training requires one probability matrix for a single target")
        return Self._response(outputs.pop())

    @staticmethod
    def _native_probabilities(
        model: Self.E, X: Self.Input
    ) raises -> NDArray[Self.probability_dtype] where (
        Self.probability_dtype == DType.float64 and conforms_to(Self.E, ProbabilityPredictor)
    ):
        var values = Self._probability_response(model.predict_proba(X))
        # The locked compiler does not refine the return type from the where clause.
        return rebind_var[NDArray[Self.probability_dtype]](values^)

    @staticmethod
    def _self_training_probabilities(
        model: Self.E, X: Self.Input
    ) raises -> NDArray[Self.probability_dtype] where (
        Self.probability_dtype == DType.float64 and conforms_to(Self.E, _SelfTrainingProbability)
    ):
        # The locked compiler does not refine the return type from the where clause.
        return rebind_var[NDArray[Self.probability_dtype]](model.predict_proba(X))

    def has_predict_log_proba(self) raises -> Bool where (
        conforms_to(Self.E, _SelfTrainingLogProbability) or conforms_to(Self.E, LogProbabilityPredictor)
    ):
        return self._check_log_probabilities(self.estimator)

    @staticmethod
    def _native_log_probability_check(model: Self.E) raises -> Bool:
        comptime if conforms_to(Self.E, _SelfTrainingLogProbability):
            return model.has_predict_log_proba()
        return Self._native_probability_check(model)

    def predict_log_proba(
        self, X: Self.Input
    ) raises -> NDArray[DType.float64] where (
        conforms_to(Self.E, _SelfTrainingLogProbability) or conforms_to(Self.E, LogProbabilityPredictor)
    ):
        comptime if conforms_to(Self.E, _SelfTrainingLogProbability):
            return self.estimator.predict_log_proba(X)
        elif conforms_to(Self.E, LogProbabilityPredictor):
            return Self._probability_response(self.estimator.predict_log_proba(X))
        else:
            comptime assert False, "expected a log-probability provider"

    def decision_function(
        self, X: Self.Input
    ) raises -> NDArray[DType.float64] where conforms_to(Self.E, DecisionFunction):
        return Self._response(self.estimator.decision_function(X))

    def score(
        self, X: Self.Input, y: List[Self.Label]
    ) raises -> Float64 where conforms_to(Self.E, SupervisedScorer):
        # The locked compiler needs an Optional with a known destructor.
        return self._score(X, y, Optional[Self._Weight]())

    def score_weight_request(self) -> SampleWeightRequest where conforms_to(
        Self.E, SupervisedScorer & FitScoreMetadataRequestProvider
    ):
        return self.estimator.get_metadata_routing().score.copy()

    def score_with_weights(
        self, X: Self.Input, y: List[Self.Label], sample_weight: Optional[Self.Input],
    ) raises -> Float64 where conforms_to(Self.E, SupervisedScorer):
        comptime if Self._Weight == List[Float64]:
            if not sample_weight:
                return self.score(X, y)
            ref weights = rebind[NDArray[Self.dtype]](sample_weight.value())
            return self._score(
                X, y, Optional(rebind_var[Self._Weight](score_weight_list(weights)))
            )
        elif Self.dtype == DType.float32 and Self._Weight == NDArray[DType.float64]:
            if not sample_weight:
                return self.score(X, y)
            ref weights = rebind[NDArray[DType.float32]](sample_weight.value())
            return self._score(
                X, y, Optional(rebind_var[Self._Weight](Self._widen_float32(weights)))
            )
        else:
            return self._score(X, y, rebind[Optional[Self._Weight]](sample_weight))

    def _score(
        self, X: Self.Input, y: List[Self.Label], sample_weight: Optional[Self._Weight],
    ) raises -> Float64 where conforms_to(Self.E, SupervisedScorer):
        ref weights = rebind[Optional[Self.E.SampleWeight]](sample_weight)
        comptime if Self.E.Target == List[Self.Label]:
            return self.estimator.score(X, rebind[Self.E.Target](y), weights)
        else:
            var target = Self._converted_target(y)
            return self.estimator.score(X, rebind[Self.E.Target](target), weights)


comptime NumericClassifierAdapter[
    E: SupervisedEstimator & Copyable & Deinitable,
    probability_dtype: DType = DType.float64,
] = ClassifierAdapter[E, Int, probability_dtype]


def adapt_boolean_classifier[
    E: ClassifierClasses & ProbabilityPredictor & Copyable & Deinitable,
](var estimator: E) -> ClassifierAdapter[E, Bool, tagged_targets=True]:
    """Adapt a classifier using Boolean labels and None for unlabeled rows."""
    comptime Adapter = ClassifierAdapter[E, Bool, tagged_targets=True]
    # The explicit reader disambiguates the constructors on Mojo 1.0.
    return Adapter(estimator^, Adapter._ordered_classes)


def adapt_boolean_classifier[
    E: _SelfTrainingProbability & Copyable & Deinitable,
](var estimator: E) -> ClassifierAdapter[E, Bool, tagged_targets=True] where (
    not conforms_to(E, ClassifierClasses & ProbabilityPredictor)
):
    """Adapt nested Boolean self-training with optional prediction and scoring."""
    comptime Adapter = ClassifierAdapter[E, Bool, tagged_targets=True]
    return Adapter._from_self_training(estimator^, Adapter._native_log_probability_check)


def adapt_boolean_classifier[
    E: SupervisedEstimator & ProbabilityPredictor & Copyable & Deinitable,
](
    var estimator: E, read_classes: _ClassReader[E],
) -> ClassifierAdapter[E, Bool, tagged_targets=True]:
    """Use a fitted Boolean class reader and None for unlabeled rows."""
    return ClassifierAdapter[E, Bool, tagged_targets=True](estimator^, read_classes)


def adapt_floating_classifier[
    E: NumericClassifierClasses & ProbabilityPredictor & Copyable & Deinitable,
](var estimator: E) -> ClassifierAdapter[E, Scalar[E.ClassLabelDType]]:
    """Adapt a classifier using the Float32 or Float64 label dtype it declares."""
    comptime assert E.ClassLabelDType in (DType.float32, DType.float64), (
        "expected a classifier with Float32 or Float64 class labels"
    )
    return ClassifierAdapter[E, Scalar[E.ClassLabelDType]](estimator^)


def adapt_floating_classifier[
    E: SupervisedEstimator & ProbabilityPredictor & Copyable & Deinitable,
    label_dtype: DType,
    //,
](
    var estimator: E, read_classes: def(E) thin raises -> NDArray[label_dtype],
) -> ClassifierAdapter[E, Scalar[label_dtype], tagged_targets=True]:
    """Infer the tagged label type from the fitted class vector reader."""
    comptime assert label_dtype in (DType.float32, DType.float64), (
        "expected a classifier with Float32 or Float64 class labels"
    )
    comptime assert E.Target == NDArray[label_dtype], (
        "the fitted class reader must return the base classifier's target type"
    )
    return ClassifierAdapter[E, Scalar[label_dtype], tagged_targets=True](
        estimator^, rebind[_ClassReader[E]](read_classes)
    )


def adapt_integral_classifier[
    E: NumericClassifierClasses & ProbabilityPredictor & Copyable & Deinitable,
](var estimator: E) -> ClassifierAdapter[E, Scalar[E.ClassLabelDType]]:
    """Adapt a classifier without converting its integral label dtype to Int."""
    comptime assert E.ClassLabelDType.is_integral(), (
        "expected a classifier with a declared integral class label dtype"
    )
    return ClassifierAdapter[E, Scalar[E.ClassLabelDType]](estimator^)


def adapt_integral_classifier[
    E: SupervisedEstimator & ProbabilityPredictor & Copyable & Deinitable,
    label_dtype: DType,
    //,
](
    var estimator: E, read_classes: def(E) thin raises -> NDArray[label_dtype],
) -> ClassifierAdapter[
    E, Scalar[label_dtype], tagged_targets=True, array_label_dtype=label_dtype,
]:
    """Infer the tagged integral label type from the fitted class vector reader."""
    comptime assert label_dtype.is_integral(), (
        "expected a classifier with integral class labels"
    )
    comptime assert E.Target == NDArray[label_dtype], (
        "the fitted class reader must return the base classifier's target type"
    )
    return ClassifierAdapter[
        E, Scalar[label_dtype], tagged_targets=True, array_label_dtype=label_dtype,
    ](estimator^, rebind[_ClassReader[E]](read_classes))
