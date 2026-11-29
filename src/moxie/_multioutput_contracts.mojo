"""Capability contracts for dense multioutput estimators."""
from moxie.base import (
    ClassifierMixin, ProbabilityPredictor, RegressorMixin, SupervisedEstimator,
)


trait MultiOutputFitParameters(SupervisedEstimator):
    """Accept component-defined per-call arguments from an independent wrapper."""

    comptime FitParams: Movable

    def fit_with_params(
        mut self, X: Self.Input, y: Self.Target, fit_params: Self.FitParams,
    ) raises:
        """Fit on one output column, borrowing the shared fit arguments."""
        ...


trait MultiOutputClassifierAPI(ClassifierMixin):
    pass


trait MultiOutputRegressorAPI(RegressorMixin):
    pass


trait MultiOutputProbability(MultiOutputClassifierAPI, ProbabilityPredictor):
    pass
