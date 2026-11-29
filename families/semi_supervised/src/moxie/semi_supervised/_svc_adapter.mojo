"""Compose native SVC with dense self-training."""

from numojo import NDArray
from moxie.metadata_routing import SampleWeightRequest
from moxie.svm._c_svm import SVC
from moxie.svm._contracts import KernelProvider
from ._contracts import ScoreWeightEstimatorAdapter
from ._self_training import (
    DecisionEstimatorAdapter,
    LogProbabilityEstimatorAdapter,
    PredictingEstimatorAdapter,
)


def _widen_weights(
    sample_weight: Optional[NDArray[DType.float32]],
) raises -> Optional[NDArray[DType.float64]]:
    if not sample_weight:
        return None
    ref values = sample_weight.value()
    if values.ndim != 1 or values.size == 0:
        raise Error("ValueError: expected a nonempty sample_weight vector")
    if values.is_c_contiguous():
        return values.astype[DType.float64]()
    return values.contiguous().astype[DType.float64]()


struct SVCAdapter[
    L: Copyable & Comparable & Deinitable, dtype: DType = DType.float64,
    integer_sentinel: Bool = L == Int,
](
    DecisionEstimatorAdapter,
    LogProbabilityEstimatorAdapter,
    PredictingEstimatorAdapter,
    ScoreWeightEstimatorAdapter,
):
    """Adapt an SVC configured with probability=True and a built-in feature kernel."""

    comptime Input = NDArray[Self.dtype]
    comptime Label = Self.L
    comptime uses_integer_sentinel = Self.integer_sentinel
    comptime Estimator = SVC[Self.Label]

    var estimator: Self.Estimator

    def __init__(out self, var estimator: Self.Estimator):
        comptime assert Self.dtype in (DType.float32, DType.float64)
        comptime assert Self.integer_sentinel == (Self.Label == Int)
        self.estimator = estimator^

    def clone_unfitted(self) raises -> Self:
        return Self(self.estimator.__sklearn_clone__())

    def fit(mut self, X: Self.Input, y: List[Self.Label]) raises:
        if self.estimator.pairwise_input():
            raise Error(
                "ValueError: self-training subsets feature rows and requires a feature kernel"
            )
        comptime if Self.dtype == DType.float32:
            _ = self.estimator.fit(rebind[NDArray[DType.float32]](X), y)
        else:
            _ = self.estimator.fit(rebind[NDArray[DType.float64]](X), y)

    def has_predict_proba(self) raises -> Bool:
        return self.estimator.has_predict_proba()

    def classes(self) raises -> List[Self.Label]:
        return self.estimator.get_classes()

    def predict(self, X: Self.Input) raises -> List[Self.Label]:
        comptime if Self.dtype == DType.float32:
            return self.estimator.predict(rebind[NDArray[DType.float32]](X))
        else:
            return self.estimator.predict(rebind[NDArray[DType.float64]](X))

    def predict_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        comptime if Self.dtype == DType.float32:
            return self.estimator.predict_proba(rebind[NDArray[DType.float32]](X))
        else:
            return self.estimator.predict_proba(rebind[NDArray[DType.float64]](X))

    def has_predict_log_proba(self) raises -> Bool:
        return self.has_predict_proba()

    def predict_log_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        comptime if Self.dtype == DType.float32:
            return self.estimator.predict_log_proba(rebind[NDArray[DType.float32]](X))
        else:
            return self.estimator.predict_log_proba(rebind[NDArray[DType.float64]](X))

    def decision_function(self, X: Self.Input) raises -> NDArray[DType.float64]:
        comptime if Self.dtype == DType.float32:
            return self.estimator.decision_function(rebind[NDArray[DType.float32]](X))
        else:
            return self.estimator.decision_function(rebind[NDArray[DType.float64]](X))

    def score(self, X: Self.Input, y: List[Self.Label]) raises -> Float64:
        return self.score_with_weights(X, y, None)

    def score_weight_request(self) -> SampleWeightRequest:
        return self.estimator.get_metadata_routing().score.copy()

    def score_with_weights(
        self, X: Self.Input, y: List[Self.Label], sample_weight: Optional[Self.Input],
    ) raises -> Float64:
        comptime if Self.dtype == DType.float32:
            return self.estimator.score(
                rebind[NDArray[DType.float32]](X), y,
                _widen_weights(rebind[Optional[NDArray[DType.float32]]](sample_weight)),
            )
        else:
            return self.estimator.score(
                rebind[NDArray[DType.float64]](X), y,
                rebind[Optional[NDArray[DType.float64]]](sample_weight),
            )


struct CallableSVCAdapter[
    L: Copyable & Comparable & Deinitable,
    Provider: KernelProvider & Copyable & Deinitable,
    dtype: DType = DType.float64,
    integer_sentinel: Bool = L == Int,
](
    DecisionEstimatorAdapter,
    LogProbabilityEstimatorAdapter,
    PredictingEstimatorAdapter,
    ScoreWeightEstimatorAdapter,
):
    """Adapt a native SVC with a typed callable feature kernel."""

    comptime Input = NDArray[Self.dtype]
    comptime Label = Self.L
    comptime uses_integer_sentinel = Self.integer_sentinel
    comptime Estimator = SVC[Self.Label]

    var estimator: Self.Estimator
    var provider: Self.Provider

    def __init__(out self, var estimator: Self.Estimator, var provider: Self.Provider):
        comptime assert Self.dtype in (DType.float32, DType.float64)
        comptime assert Self.integer_sentinel == (Self.Label == Int)
        self.estimator = estimator^
        self.provider = provider^

    def clone_unfitted(self) raises -> Self:
        return Self(self.estimator.__sklearn_clone__(), self.provider.copy())

    def fit(mut self, X: Self.Input, y: List[Self.Label]) raises:
        comptime if Self.dtype == DType.float32:
            _ = self.estimator.fit_with_kernel(
                rebind[NDArray[DType.float32]](X), y, self.provider
            )
        else:
            _ = self.estimator.fit_with_kernel(
                rebind[NDArray[DType.float64]](X), y, self.provider
            )

    def has_predict_proba(self) raises -> Bool:
        return self.estimator.has_predict_proba()

    def classes(self) raises -> List[Self.Label]:
        return self.estimator.get_classes()

    def predict(self, X: Self.Input) raises -> List[Self.Label]:
        comptime if Self.dtype == DType.float32:
            return self.estimator.predict(rebind[NDArray[DType.float32]](X), self.provider)
        else:
            return self.estimator.predict(rebind[NDArray[DType.float64]](X), self.provider)

    def predict_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        comptime if Self.dtype == DType.float32:
            return self.estimator.predict_proba(rebind[NDArray[DType.float32]](X), self.provider)
        else:
            return self.estimator.predict_proba(rebind[NDArray[DType.float64]](X), self.provider)

    def has_predict_log_proba(self) raises -> Bool:
        return self.has_predict_proba()

    def predict_log_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        comptime if Self.dtype == DType.float32:
            return self.estimator.predict_log_proba(
                rebind[NDArray[DType.float32]](X), self.provider
            )
        else:
            return self.estimator.predict_log_proba(
                rebind[NDArray[DType.float64]](X), self.provider
            )

    def decision_function(self, X: Self.Input) raises -> NDArray[DType.float64]:
        comptime if Self.dtype == DType.float32:
            return self.estimator.decision_function(
                rebind[NDArray[DType.float32]](X), self.provider
            )
        else:
            return self.estimator.decision_function(
                rebind[NDArray[DType.float64]](X), self.provider
            )

    def score(self, X: Self.Input, y: List[Self.Label]) raises -> Float64:
        return self.score_with_weights(X, y, None)

    def score_weight_request(self) -> SampleWeightRequest:
        return self.estimator.get_metadata_routing().score.copy()

    def score_with_weights(
        self, X: Self.Input, y: List[Self.Label], sample_weight: Optional[Self.Input],
    ) raises -> Float64:
        comptime if Self.dtype == DType.float32:
            return self.estimator.score(
                rebind[NDArray[DType.float32]](X), y, self.provider,
                _widen_weights(rebind[Optional[NDArray[DType.float32]]](sample_weight)),
            )
        else:
            return self.estimator.score(
                rebind[NDArray[DType.float64]](X), y, self.provider,
                rebind[Optional[NDArray[DType.float64]]](sample_weight),
            )


def adapt_floating_svc[label_dtype: DType, //, dtype: DType = DType.float64](
    var estimator: SVC[Scalar[label_dtype]],
) -> SVCAdapter[Scalar[label_dtype], dtype, False]:
    """Adapt a built-in SVC kernel for tagged floating-point targets."""
    comptime assert label_dtype in (DType.float32, DType.float64), (
        "expected an SVC with Float32 or Float64 class labels"
    )
    return SVCAdapter[Scalar[label_dtype], dtype, False](estimator^)


def adapt_floating_svc[
    label_dtype: DType,
    Provider: KernelProvider & Copyable & Deinitable,
    //,
    dtype: DType = DType.float64,
](
    var estimator: SVC[Scalar[label_dtype]], var provider: Provider,
) -> CallableSVCAdapter[Scalar[label_dtype], Provider, dtype, False]:
    """Adapt a typed callable SVC kernel for tagged floating-point targets."""
    comptime assert label_dtype in (DType.float32, DType.float64), (
        "expected an SVC with Float32 or Float64 class labels"
    )
    return CallableSVCAdapter[Scalar[label_dtype], Provider, dtype, False](
        estimator^, provider^
    )
