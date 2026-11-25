"""Adapt classifiers that expose ordered integer classes through moxie.base."""

from numojo import Item, NDArray, Shape
from moxie.base import (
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


struct NumericClassifierAdapter[
    E: NumericClassifierClasses & ProbabilityPredictor & Copyable & Deinitable,
](
    PredictingEstimatorAdapter,
    ScoringEstimatorAdapter,
    LogProbabilityEstimatorAdapter where conforms_to(E, LogProbabilityPredictor),
    DecisionEstimatorAdapter where conforms_to(E, DecisionFunction),
):
    """Use signed integer labels and dense Float32/Float64 probabilities."""

    comptime dtype = (
        DType.float32 if Self.E.Input == NDArray[DType.float32] else DType.float64
    )
    comptime Input = NDArray[Self.dtype]
    comptime Label = Int

    var estimator: Self.E

    def __init__(out self, var estimator: Self.E):
        comptime assert (
            Self.E.Input == Self.Input
        ), "expected Float32 or Float64 dense features"
        comptime assert (
            Self.E.Target == List[Int] or Self.E.Target == NDArray[DType.int64]
        ), "expected List[Int] or NDArray[DType.int64] targets"
        self.estimator = estimator^

    def clone_unfitted(self) raises -> Self:
        return Self(self.estimator.__sklearn_clone__())

    def fit(mut self, X: Self.Input, y: List[Int]) raises:
        ref features = rebind[Self.E.Input](X)
        comptime if Self.E.Target == List[Int]:
            _ = self.estimator.fit(features, rebind[Self.E.Target](y))
        else:
            _ = self.estimator.fit(features, rebind[Self.E.Target](_label_array(y)))

    @staticmethod
    def _labels[T: Movable](var values: T) raises -> List[Int]:
        comptime assert (
            T == List[Int] or T == NDArray[DType.int64]
        ), "expected List[Int] or NDArray[DType.int64] labels"
        comptime if T == List[Int]:
            return rebind_var[List[Int]](values^)
        else:
            var labels = rebind_var[NDArray[DType.int64]](values^)
            return _label_list(labels)

    def classes(self) raises -> List[Int]:
        return Self._labels(self.estimator.get_classes())

    def predict(self, X: Self.Input) raises -> List[Int]:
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

    def score(self, X: Self.Input, y: List[Int]) raises -> Float64:
        comptime assert Self.E.SampleWeight == Self.Input, "expected dense sample weights"
        var weights = Optional[Self.Input]()
        ref sample_weight = rebind[Optional[Self.E.SampleWeight]](weights)
        ref features = rebind[Self.E.Input](X)
        comptime if Self.E.Target == List[Int]:
            return self.estimator.score(features, rebind[Self.E.Target](y), sample_weight)
        else:
            return self.estimator.score(
                features, rebind[Self.E.Target](_label_array(y)), sample_weight
            )
