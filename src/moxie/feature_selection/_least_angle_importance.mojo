"""Coefficient adapters for native least-angle regressors."""

from moxie.base import RegressorMixin
from moxie.linear_model._lars_cv import _LeastAngleCV
from moxie.linear_model._lars_estimator import _LeastAngle
from moxie.linear_model._lasso_lars_ic import LassoLarsIC
from ._model_importance import SelectionEstimator


struct _LeastAngleImportance[lasso: Bool, dt: DType](
    RegressorMixin,
    SelectionEstimator,
):
    """Use fitted least-angle coefficients as dense feature importances."""

    comptime dtype = Self.dt
    comptime Model = _LeastAngle[Self.lasso, Self.dtype]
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

    def set_params[
        origin: MutOrigin, params_origin: ImmOrigin
    ](ref[origin] self, ref[params_origin] params: Self.Params,) raises -> ref[self] Self:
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
                "ValueError: least-angle regression does not support sample_weight"
                " during fit"
            )
        if not y:
            raise Error("ValueError: least-angle regression requires y")
        _ = self.fit(X, y.value())

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin
    ](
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
            raise Error("NotFittedError: underlying least-angle estimator is not fitted")
        return self.model.n_features_in_

    def feature_importances(self) raises -> Self.Input:
        _ = self.n_features()
        return self.model.coef_.copy()

    def importances(self, getter: String) raises -> Self.Input:
        if getter != "auto" and getter != "coef_":
            raise Error("ValueError: least-angle regressors expose coef_")
        return self.feature_importances()

    def uses_l1_threshold(self) -> Bool:
        return Self.lasso


comptime LarsImportance[dt: DType = DType.float64] = _LeastAngleImportance[False, dt]
comptime LassoLarsImportance[dt: DType = DType.float64] = _LeastAngleImportance[True, dt]


struct _LeastAngleCVImportance[lasso: Bool, dt: DType](
    RegressorMixin,
    SelectionEstimator,
):
    """Use cross-validated least-angle coefficients as dense feature importances."""

    comptime dtype = Self.dt
    comptime Model = _LeastAngleCV[Self.lasso, Self.dtype]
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

    def set_params[
        origin: MutOrigin, params_origin: ImmOrigin
    ](ref[origin] self, ref[params_origin] params: Self.Params,) raises -> ref[self] Self:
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
                "ValueError: least-angle regression does not support sample_weight"
                " during fit"
            )
        if not y:
            raise Error("ValueError: least-angle regression requires y")
        _ = self.fit(X, y.value())

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin
    ](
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
            raise Error("NotFittedError: underlying least-angle estimator is not fitted")
        return self.model.n_features_in_

    def feature_importances(self) raises -> Self.Input:
        _ = self.n_features()
        return self.model.coef_.copy()

    def importances(self, getter: String) raises -> Self.Input:
        if getter != "auto" and getter != "coef_":
            raise Error("ValueError: least-angle regressors expose coef_")
        return self.feature_importances()

    def uses_l1_threshold(self) -> Bool:
        return Self.lasso


comptime LarsCVImportance[dt: DType = DType.float64] = _LeastAngleCVImportance[False, dt]
comptime LassoLarsCVImportance[dt: DType = DType.float64] = _LeastAngleCVImportance[True, dt]


struct LassoLarsICImportance[dt: DType = DType.float64](
    RegressorMixin,
    SelectionEstimator,
):
    """Use information criterion-selected Lasso coefficients as dense feature importances."""

    comptime dtype = Self.dt
    comptime Model = LassoLarsIC[Self.dtype]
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

    def set_params[
        origin: MutOrigin, params_origin: ImmOrigin
    ](ref[origin] self, ref[params_origin] params: Self.Params,) raises -> ref[self] Self:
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
                "ValueError: LassoLarsIC does not support sample_weight"
                " during fit"
            )
        if not y:
            raise Error("ValueError: LassoLarsIC requires y")
        _ = self.fit(X, y.value())

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin
    ](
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
            raise Error("NotFittedError: underlying LassoLarsIC estimator is not fitted")
        return self.model.n_features_in_

    def feature_importances(self) raises -> Self.Input:
        _ = self.n_features()
        return self.model.coef_.copy()

    def importances(self, getter: String) raises -> Self.Input:
        if getter != "auto" and getter != "coef_":
            raise Error("ValueError: LassoLarsIC exposes coef_")
        return self.feature_importances()

    def uses_l1_threshold(self) -> Bool:
        return True
