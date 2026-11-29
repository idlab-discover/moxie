"""Coefficient adapters for native orthogonal matching pursuit regressors."""

from moxie.base import RegressorMixin
from moxie.linear_model._omp_cv import OrthogonalMatchingPursuitCV
from moxie.linear_model._omp_estimator import OrthogonalMatchingPursuit

from ._model_importance import SelectionEstimator


struct OrthogonalMatchingPursuitImportance[dt: DType = DType.float64](
    RegressorMixin, SelectionEstimator,
):
    """Expose fitted pursuit coefficients in input feature order."""

    comptime dtype = Self.dt
    comptime Model = OrthogonalMatchingPursuit[Self.dtype]
    comptime Input = Self.Model.Input
    comptime Target = Self.Model.Target
    comptime Prediction = Self.Model.Prediction
    comptime SampleWeight = Self.Model.SampleWeight
    comptime Params = Self.Model.Params

    var model: Self.Model

    def __init__(out self, var model: Self.Model):
        self.model = model^

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.model.get_params(deep)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _ = self.model.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self.model.__sklearn_clone__())

    def __sklearn_is_fitted__(self) -> Bool:
        return self.model.__sklearn_is_fitted__()

    def fit_selection(
        mut self,
        X: Self.Input,
        y: Optional[Self.Target],
        sample_weight: Optional[Self.SampleWeight],
    ) raises:
        if sample_weight:
            raise Error(
                "ValueError: orthogonal matching pursuit does not support"
                " sample_weight during fit"
            )
        if not y:
            raise Error("ValueError: orthogonal matching pursuit requires y")
        _ = self.fit(X, y.value())

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        _ = self.model.fit(X, y)
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        return self.model.predict(X)

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return self.model.score(X, y, sample_weight)

    def n_features(self) raises -> Int:
        if not self.__sklearn_is_fitted__():
            raise Error("NotFittedError: underlying pursuit estimator is not fitted")
        return self.model.n_features_in_

    def feature_importances(self) raises -> Self.Input:
        _ = self.n_features()
        return self.model.coef_.copy()

    def importances(self, getter: String) raises -> Self.Input:
        if getter != "auto" and getter != "coef_":
            raise Error("ValueError: orthogonal matching pursuit exposes coef_")
        return self.feature_importances()

    def uses_l1_threshold(self) -> Bool:
        return False


struct OrthogonalMatchingPursuitCVImportance[dt: DType = DType.float64](
    RegressorMixin, SelectionEstimator,
):
    """Expose coefficients from the cross-validated pursuit regressor."""

    comptime dtype = Self.dt
    comptime Model = OrthogonalMatchingPursuitCV[Self.dtype]
    comptime Input = Self.Model.Input
    comptime Target = Self.Model.Target
    comptime Prediction = Self.Model.Prediction
    comptime SampleWeight = Self.Model.SampleWeight
    comptime Params = Self.Model.Params

    var model: Self.Model

    def __init__(out self, var model: Self.Model):
        self.model = model^

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.model.get_params(deep)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _ = self.model.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self.model.__sklearn_clone__())

    def __sklearn_is_fitted__(self) -> Bool:
        return self.model.__sklearn_is_fitted__()

    def fit_selection(
        mut self,
        X: Self.Input,
        y: Optional[Self.Target],
        sample_weight: Optional[Self.SampleWeight],
    ) raises:
        if sample_weight:
            raise Error(
                "ValueError: orthogonal matching pursuit does not support"
                " sample_weight during fit"
            )
        if not y:
            raise Error("ValueError: orthogonal matching pursuit requires y")
        _ = self.fit(X, y.value())

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        _ = self.model.fit(X, y)
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        return self.model.predict(X)

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return self.model.score(X, y, sample_weight)

    def n_features(self) raises -> Int:
        if not self.__sklearn_is_fitted__():
            raise Error("NotFittedError: underlying pursuit estimator is not fitted")
        return self.model.n_features_in_

    def feature_importances(self) raises -> Self.Input:
        _ = self.n_features()
        return self.model.coef_.copy()

    def importances(self, getter: String) raises -> Self.Input:
        if getter != "auto" and getter != "coef_":
            raise Error("ValueError: orthogonal matching pursuit exposes coef_")
        return self.feature_importances()

    def uses_l1_threshold(self) -> Bool:
        return False
