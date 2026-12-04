"""Capability contracts for dense multioutput estimators."""
from moxie.base import (
    ClassifierMixin, IncrementalClassifier, IncrementalRegressor,
    ProbabilityPredictor, RegressorMixin, SupervisedEstimator,
)


trait MultiOutputFitParameters(SupervisedEstimator):
    """Accept component-defined per-call arguments from a multioutput wrapper."""

    comptime FitParams: Movable & Deinitable

    def fit_with_params(
        mut self, X: Self.Input, y: Self.Target, fit_params: Self.FitParams,
    ) raises:
        """Fit on one output column, borrowing the shared fit arguments."""
        ...


trait MultiOutputFitMetadata(MultiOutputFitParameters):
    """Resolve named fit metadata against a component's configured requests."""

    comptime FitMetadata: Movable

    def route_fit_metadata(self, metadata: Self.FitMetadata) raises -> Self.FitParams:
        """Validate metadata keys and return the arguments to pass to each clone."""
        ...


trait MultiOutputRegressorPartialFitParameters(IncrementalRegressor):
    """Accept component-defined per-call arguments for incremental regression."""

    comptime PartialFitParams: Movable & Deinitable

    def partial_fit_with_params(
        mut self, X: Self.Input, y: Self.Target, partial_fit_params: Self.PartialFitParams,
    ) raises:
        ...


trait MultiOutputClassifierPartialFitParameters(IncrementalClassifier):
    """Accept component-defined per-call arguments for incremental classification."""

    comptime PartialFitParams: Movable & Deinitable

    def partial_fit_with_params(
        mut self, X: Self.Input, y: Self.Target, classes: Optional[Self.Classes],
        partial_fit_params: Self.PartialFitParams,
    ) raises:
        ...


trait MultiOutputRegressorPartialFitMetadata(MultiOutputRegressorPartialFitParameters):
    """Resolve named incremental metadata for a regression component."""

    comptime PartialFitMetadata: Movable

    def route_partial_fit_metadata(
        self, metadata: Self.PartialFitMetadata,
    ) raises -> Self.PartialFitParams:
        """Validate caller keys and return the arguments for each output."""
        ...


trait MultiOutputClassifierPartialFitMetadata(MultiOutputClassifierPartialFitParameters):
    """Resolve named incremental metadata for a classification component."""

    comptime PartialFitMetadata: Movable

    def route_partial_fit_metadata(
        self, metadata: Self.PartialFitMetadata,
    ) raises -> Self.PartialFitParams:
        """Validate caller keys and return the arguments for each output."""
        ...


trait MultiOutputClassifierAPI(ClassifierMixin):
    pass


trait MultiOutputRegressorAPI(RegressorMixin):
    pass


trait MultiOutputProbability(MultiOutputClassifierAPI, ProbabilityPredictor):
    pass
