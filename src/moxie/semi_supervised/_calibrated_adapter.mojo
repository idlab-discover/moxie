"""Compose native calibrated classifiers with dense self-training."""

from numojo import NDArray, Shape
from moxie._calibration_cv import (
    CalibratedClassifierCV,
    CalibrationEstimator,
    MAX_INTEGRAL_LABEL,
)
from moxie.metadata_routing import SampleWeightRequest
from ._contracts import ScoreWeightEstimatorAdapter
from ._self_training import PredictingEstimatorAdapter


def _calibration_targets(labels: List[Int]) raises -> NDArray[DType.float64]:
    var values = NDArray[DType.float64](Shape(len(labels)))
    for i in range(len(labels)):
        var label = labels[i]
        if label < -MAX_INTEGRAL_LABEL or label > MAX_INTEGRAL_LABEL:
            raise Error("ValueError: class label is outside calibration's integral label range")
        values.unsafe_set(i, Float64(label))
    return values^


def _integer_labels(values: NDArray[DType.float64]) raises -> List[Int]:
    var labels = List[Int](capacity=values.size)
    for i in range(values.size):
        labels.append(Int(values.item(i)))
    return labels^


@fieldwise_init
struct CalibratedClassifierAdapter[E: CalibrationEstimator](
    PredictingEstimatorAdapter, ScoreWeightEstimatorAdapter,
):
    """Expose a calibrated classifier with Float64 features and integer labels."""

    comptime Input = NDArray[DType.float64]
    comptime Label = Int

    var estimator: CalibratedClassifierCV[Self.E]

    def clone_unfitted(self) raises -> Self:
        return Self(self.estimator.__sklearn_clone__())

    def fit(mut self, X: Self.Input, y: List[Int]) raises:
        _ = self.estimator.fit(X, _calibration_targets(y))

    def classes(self) raises -> List[Int]:
        return _integer_labels(self.estimator.class_labels())

    def predict(self, X: Self.Input) raises -> List[Int]:
        return _integer_labels(self.estimator.predict(X))

    def predict_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        return self.estimator.predict_proba(X)

    def score(self, X: Self.Input, y: List[Int]) raises -> Float64:
        return self.score_with_weights(X, y, None)

    def score_weight_request(self) -> SampleWeightRequest:
        return self.estimator.get_metadata_routing().score.copy()

    def score_with_weights(
        self, X: Self.Input, y: List[Int], sample_weight: Optional[Self.Input],
    ) raises -> Float64:
        var targets = _calibration_targets(y)
        if sample_weight:
            ref weights = sample_weight.value()
            # Calibration reads weights with NuMojo's linear item accessor.
            if weights.ndim == 1 and weights.size > 0 and not weights.is_c_contiguous():
                return self.estimator.score(X, targets, weights.contiguous())
        return self.estimator.score(X, targets, sample_weight)
