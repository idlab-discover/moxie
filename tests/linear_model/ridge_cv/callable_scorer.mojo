from numojo import NDArray

from moxie.base import NumericClassifierClasses, Predictor
from moxie.linear_model import LinearClassifier, RidgeCVScorer, RidgeClassifierCVScorer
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


@fieldwise_init
struct ClassifierValidationScorer(RidgeClassifierCVScorer, Copyable):
    var offset: Float64
    var fail: Bool

    def score[E: LinearClassifier & NumericClassifierClasses](
        self, estimator: E, X: E.Input, y: E.Target,
        sample_weight: Optional[E.SampleWeight],
    ) raises -> Float64:
        if self.fail:
            raise Error("ValueError: classifier callable failed")
        if not sample_weight:
            raise Error("ValueError: expected combined sample weights")
        var classes = rebind_var[NDArray[E.ClassLabelDType]](estimator.get_classes())
        var first: Float64
        comptime if E.Decision == NDArray[DType.float32]:
            var decision = rebind_var[NDArray[DType.float32]](estimator.decision_function(X))
            first = Float64(decision.unsafe_get(0))
        else:
            var decision = rebind_var[NDArray[DType.float64]](estimator.decision_function(X))
            first = decision.unsafe_get(0)
        return (
            self.offset + 0.25 * first + 0.125 * Float64(classes.size)
            + estimator.score(X, y, sample_weight)
        )
