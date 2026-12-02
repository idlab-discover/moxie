"""Coefficient adapters for native multi-task coordinate-descent models."""

from moxie.base import RegressorMixin, WeightedSupervisedEstimator
from moxie.linear_model._multitask import _MultiTask
from ._model_importance import SelectionEstimator
from moxie.utils.validation import not_fitted_error


struct _MultiTaskImportance[lasso: Bool, dt: DType](
    SelectionEstimator, RegressorMixin, WeightedSupervisedEstimator,
):
    comptime dtype = Self.dt
    comptime Model = _MultiTask[Self.lasso, Self.dtype]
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
        mut self, X: Self.Input, y: Optional[Self.Target],
        sample_weight: Optional[Self.SampleWeight],
    ) raises:
        if not y:
            raise Error("ValueError: multi-task regression requires y")
        if sample_weight:
            _ = self.model.fit(X, y.value(), sample_weight=sample_weight.value())
        else:
            _ = self.model.fit(X, y.value())

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        _ = self.model.fit(X, y)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        _ = self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        return self.model.predict(X)

    def score(
        self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return self.model.score(X, y, sample_weight)

    def n_features(self) raises -> Int:
        if not self.__sklearn_is_fitted__():
            raise not_fitted_error[Self.Model]()
        return self.model.n_features_in_

    def feature_importances(self) raises -> Self.Input:
        _ = self.n_features()
        return self.model.coef_.copy()

    def importances(self, getter: String) raises -> Self.Input:
        if getter != "auto" and getter != "coef_":
            raise Error("ValueError: multi-task estimators expose coef_")
        return self.feature_importances()

    def uses_l1_threshold(self) -> Bool:
        return Self.lasso


comptime MultiTaskLassoImportance[dt: DType = DType.float64] = _MultiTaskImportance[True, dt]
comptime MultiTaskElasticNetImportance[dt: DType = DType.float64] = _MultiTaskImportance[False, dt]
