"""Adapt native classifiers with ordered classes for self-training."""

from numojo import Item, NDArray, Shape
from moxie.base import (
    ClassifierMixin,
    DecisionFunction,
    LogProbabilityPredictor,
    NumericClassifierClasses,
    ProbabilityPredictor,
)
from ._contracts import ScoringEstimatorAdapter
from ._self_training import (
    DecisionEstimatorAdapter,
    LogProbabilityEstimatorAdapter,
    PredictingEstimatorAdapter,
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


comptime _ClassReader[E: ClassifierMixin] = def(E) thin raises -> E.Target


struct ClassifierAdapter[
    E: ClassifierMixin & ProbabilityPredictor & Copyable & Deinitable,
    L: Copyable & Equatable & Deinitable = (
        String if E.Target == List[String] else Int
    ),
](
    PredictingEstimatorAdapter,
    ScoringEstimatorAdapter,
    LogProbabilityEstimatorAdapter where conforms_to(E, LogProbabilityPredictor),
    DecisionEstimatorAdapter where conforms_to(E, DecisionFunction),
):
    """Use native class labels and dense Float32/Float64 probabilities."""

    comptime dtype = (
        DType.float32 if Self.E.Input == NDArray[DType.float32] else DType.float64
    )
    comptime Input = NDArray[Self.dtype]
    comptime Label = Self.L
    comptime _Weight = (
        List[Float64] if Self.E.SampleWeight == List[Float64] else Self.Input
    )

    var estimator: Self.E
    var _read_classes: _ClassReader[Self.E]

    def __init__(
        out self, var estimator: Self.E
    ) where conforms_to(Self.E, NumericClassifierClasses):
        self = Self(estimator^, Self._ordered_classes)

    def __init__(
        out self, var estimator: Self.E, read_classes: _ClassReader[Self.E]
    ):
        comptime assert (
            Self.E.Input == Self.Input
        ), "expected Float32 or Float64 dense features"
        comptime assert (
            Self.E.Target == List[Self.Label]
            or (Self.Label == Int and Self.E.Target == NDArray[DType.int64])
        ), "expected a list of labels or an Int64 array with Int labels"
        comptime assert (
            Self.E.SampleWeight == Self._Weight
        ), "expected dense sample weights or List[Float64]"
        self.estimator = estimator^
        self._read_classes = read_classes

    @staticmethod
    def _ordered_classes(
        model: Self.E
    ) raises -> Self.E.Target where conforms_to(Self.E, NumericClassifierClasses):
        return model.get_classes()

    def clone_unfitted(self) raises -> Self:
        return Self(self.estimator.__sklearn_clone__(), self._read_classes)

    def fit(mut self, X: Self.Input, y: List[Self.Label]) raises:
        ref features = rebind[Self.E.Input](X)
        comptime if Self.E.Target == List[Self.Label]:
            _ = self.estimator.fit(features, rebind[Self.E.Target](y))
        else:
            var target = _label_array(rebind[List[Int]](y))
            _ = self.estimator.fit(features, rebind[Self.E.Target](target))

    @staticmethod
    def _labels[T: Movable](var values: T) raises -> List[Self.Label]:
        comptime assert (
            T == List[Self.Label] or (Self.Label == Int and T == NDArray[DType.int64])
        ), "expected a list of labels or an Int64 array with Int labels"
        comptime if T == List[Self.Label]:
            return rebind_var[List[Self.Label]](values^)
        else:
            var labels = rebind_var[NDArray[DType.int64]](values^)
            return rebind_var[List[Self.Label]](_label_list(labels))

    def classes(self) raises -> List[Self.Label]:
        if not self.estimator.__sklearn_is_fitted__():
            raise Error("NotFittedError: fit the base classifier first")
        return Self._labels(self._read_classes(self.estimator))

    def predict(self, X: Self.Input) raises -> List[Self.Label]:
        return Self._labels(self.estimator.predict(rebind[Self.E.Input](X)))

    @staticmethod
    def _response[T: Movable](var values: T) raises -> NDArray[DType.float64]:
        comptime assert (
            T == NDArray[DType.float64] or T == NDArray[DType.float32]
        ), "expected Float32 or Float64 dense classifier responses"
        comptime if T == NDArray[DType.float64]:
            return rebind_var[NDArray[DType.float64]](values^)
        else:
            var response = rebind_var[NDArray[DType.float32]](values^)
            if response.size > 0 and not (
                response.is_c_contiguous() or response.is_f_contiguous()
            ):
                # NuMojo's dtype cast reads consecutive elements.
                response = response.contiguous()
            return response.astype[DType.float64]()

    def predict_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        return Self._response(self.estimator.predict_proba(rebind[Self.E.Input](X)))

    def predict_log_proba(
        self, X: Self.Input
    ) raises -> NDArray[DType.float64] where conforms_to(Self.E, LogProbabilityPredictor):
        return Self._response(self.estimator.predict_log_proba(rebind[Self.E.Input](X)))

    def decision_function(
        self, X: Self.Input
    ) raises -> NDArray[DType.float64] where conforms_to(Self.E, DecisionFunction):
        return Self._response(self.estimator.decision_function(rebind[Self.E.Input](X)))

    def score(self, X: Self.Input, y: List[Self.Label]) raises -> Float64:
        ref features = rebind[Self.E.Input](X)
        # The locked compiler needs an empty Optional with a known destructor.
        var no_weights = Optional[Self._Weight]()
        ref weights = rebind[Optional[Self.E.SampleWeight]](no_weights)
        comptime if Self.E.Target == List[Self.Label]:
            return self.estimator.score(features, rebind[Self.E.Target](y), weights)
        else:
            var target = _label_array(rebind[List[Int]](y))
            return self.estimator.score(features, rebind[Self.E.Target](target), weights)


comptime NumericClassifierAdapter[
    E: ClassifierMixin & ProbabilityPredictor & Copyable & Deinitable,
] = ClassifierAdapter[E, Int]
