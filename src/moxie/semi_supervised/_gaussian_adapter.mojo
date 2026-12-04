"""GaussianNB composition using the native classifier owned by Moxie."""
from numojo import NDArray
from moxie.naive_bayes._gaussian import GaussianNB
from moxie.naive_bayes._dense import IntListDomain
from moxie.metadata_routing import SampleWeightRequest
from ._contracts import ScoreWeightEstimatorAdapter, score_weight_list
from ._self_training import PredictingEstimatorAdapter, LogProbabilityEstimatorAdapter

struct GaussianNBAdapter[dtype: DType = DType.float64](
    ScoreWeightEstimatorAdapter, PredictingEstimatorAdapter, LogProbabilityEstimatorAdapter,
):
    comptime Input = NDArray[Self.dtype]
    comptime Label = Int
    comptime Estimator = GaussianNB[IntListDomain, Self.dtype]
    var estimator: Self.Estimator
    def __init__(out self, var estimator: Self.Estimator):
        self.estimator = estimator^
    def clone_unfitted(self) raises -> Self:
        return Self(self.estimator.__sklearn_clone__())
    def fit(mut self, X: Self.Input, y: List[Int]) raises:
        self.estimator.fit(X, y)
    def classes(self) raises -> List[Int]:
        return self.estimator.classes_.copy()
    def predict_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        return self.estimator.predict_proba(X).astype[DType.float64]()

    def probability_threshold(self, threshold: Float64) -> Float64:
        comptime if Self.dtype == DType.float32:
            return Float64(Float32(threshold))
        return threshold

    def predict_log_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        return self.estimator.predict_log_proba(X).astype[DType.float64]()
    def predict(self, X: Self.Input) raises -> List[Int]:
        return self.estimator.predict(X)
    def score(self, X: Self.Input, y: List[Int]) raises -> Float64:
        return self.estimator.score(X, y)

    def score_weight_request(self) -> SampleWeightRequest:
        return self.estimator.get_metadata_routing().score.copy()

    def score_with_weights(
        self, X: Self.Input, y: List[Int], sample_weight: Optional[Self.Input],
    ) raises -> Float64:
        if sample_weight:
            return self.estimator.score(X, y, score_weight_list(sample_weight.value()))
        return self.score(X, y)
