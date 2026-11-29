from numojo import NDArray

from moxie.base import Predictor
from moxie.linear_model import RidgeCVScorer
from moxie.metrics._regression import mean_absolute_error


@fieldwise_init
struct ValidationScorer(RidgeCVScorer, Copyable):
    var offset: Float64
    var fail: Bool

    def score[dtype: DType, E: Predictor](
        self, estimator: E, X: E.Input, y: NDArray[dtype],
        sample_weight: Optional[NDArray[dtype]],
    ) raises -> Float64:
        comptime assert E.Input == NDArray[dtype]
        comptime assert E.Prediction == NDArray[dtype]
        if self.fail:
            raise Error("ValueError: callable failed")
        var predictions = rebind_var[NDArray[dtype]](estimator.predict(X))
        ref inputs = rebind[NDArray[dtype]](X)
        var weights = Optional[NDArray[DType.float64]](None)
        if sample_weight:
            weights = sample_weight.value().astype[DType.float64]()
        return (
            self.offset + 0.01 * Float64(inputs.unsafe_get(0)) + 0.05 * Float64(y.ndim)
            - mean_absolute_error(y, predictions, sample_weight=weights)
        )
