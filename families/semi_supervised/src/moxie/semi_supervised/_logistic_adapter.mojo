"""Compose native logistic regression with dense self-training."""

from numojo import NDArray
from moxie.linear_model._logistic import LogisticRegression
from moxie.metadata_routing import SampleWeightRequest, SampleWeightUpdate
from moxie.utils.validation import check_is_fitted
from ._contracts import ScoreWeightEstimatorAdapter
from ._numeric_adapter import _label_array, _label_list
from ._self_training import (
    DecisionEstimatorAdapter,
    LogProbabilityEstimatorAdapter,
    PredictingEstimatorAdapter,
)


struct LogisticRegressionAdapter[dtype: DType = DType.float64](
    DecisionEstimatorAdapter,
    LogProbabilityEstimatorAdapter,
    PredictingEstimatorAdapter,
    ScoreWeightEstimatorAdapter,
):
    """Adapt Float32/Float64 logistic regression with signed 64-bit labels."""

    comptime Input = NDArray[Self.dtype]
    comptime Label = Int
    comptime Estimator = LogisticRegression[Self.dtype, DType.int64]

    var estimator: Self.Estimator
    var _score_request: SampleWeightRequest

    def __init__(out self, var estimator: Self.Estimator):
        self.estimator = estimator^
        self._score_request = SampleWeightRequest()

    def set_score_request[origin: MutOrigin](
        ref[origin] self, *, sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        """Configure how a parent supplies sample weights to score."""
        self._score_request.set(sample_weight)
        return self

    def score_weight_request(self) -> SampleWeightRequest:
        return self._score_request.copy()

    def clone_unfitted(self) raises -> Self:
        var cloned = Self(self.estimator.__sklearn_clone__())
        cloned._score_request = self._score_request.copy()
        return cloned^

    def fit(mut self, X: Self.Input, y: List[Int]) raises:
        _ = self.estimator.fit(X, _label_array(y))

    def classes(self) raises -> List[Int]:
        check_is_fitted(self.estimator)
        return _label_list(self.estimator.classes_)

    def predict(self, X: Self.Input) raises -> List[Int]:
        return _label_list(self.estimator.predict(X))

    def predict_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        return self.estimator.predict_proba(X).astype[DType.float64]()

    def probability_threshold(self, threshold: Float64) -> Float64:
        comptime if Self.dtype == DType.float32:
            return Float64(Float32(threshold))
        return threshold

    def predict_log_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        return self.estimator.predict_log_proba(X).astype[DType.float64]()

    def decision_function(self, X: Self.Input) raises -> NDArray[DType.float64]:
        return self.estimator.decision_function(X).astype[DType.float64]()

    def score(self, X: Self.Input, y: List[Int]) raises -> Float64:
        return self.score_with_weights(X, y, None)

    def score_with_weights(
        self, X: Self.Input, y: List[Int], sample_weight: Optional[Self.Input],
    ) raises -> Float64:
        return self.estimator.score(X, _label_array(y), sample_weight)
