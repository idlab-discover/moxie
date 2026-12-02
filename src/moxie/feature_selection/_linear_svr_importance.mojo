"""Coefficient adapter for the native dense LinearSVR."""

import numojo as nm
from moxie.base import RegressorMixin, WeightedSupervisedEstimator
from moxie.svm import LinearSVR
from ._model_importance import SelectionEstimator
from moxie.utils.validation import not_fitted_error


struct LinearSVRImportance[dt: DType = DType.float64](
    SelectionEstimator, RegressorMixin, WeightedSupervisedEstimator
):
    comptime dtype = Self.dt
    comptime selection_importance_dtype = DType.float64
    comptime Params = LinearSVR.Params
    comptime Input = nm.NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime SampleWeight = Self.Input
    comptime Prediction = LinearSVR.Prediction

    var model: LinearSVR

    def __init__(out self, var model: LinearSVR):
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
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

    @staticmethod
    def _model_array(values: Self.Input) raises -> LinearSVR.Input:
        comptime if Self.dtype == DType.float64:
            return rebind[LinearSVR.Input](values).contiguous()
        else:
            # NuMojo astype loads consecutive offsets.
            if values.is_c_contiguous():
                return values.astype[DType.float64]()
            return values.contiguous().astype[DType.float64]()

    @staticmethod
    def _model_weights(
        weights: Optional[Self.SampleWeight],
    ) raises -> Optional[LinearSVR.SampleWeight]:
        if weights:
            return Self._model_array(weights.value())
        return None

    def fit_selection(
        mut self, X: Self.Input, y: Optional[Self.Target],
        sample_weight: Optional[Self.SampleWeight],
    ) raises:
        if not y:
            raise Error("ValueError: LinearSVR requires y")
        self._fit(X, y.value(), Self._model_weights(sample_weight))

    def _fit(
        mut self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[LinearSVR.SampleWeight],
    ) raises:
        comptime if Self.dtype == DType.float64:
            _ = self.model.fit(
                rebind[LinearSVR.Input](X), rebind[LinearSVR.Target](y), sample_weight,
            )
        else:
            _ = self.model.fit(Self._model_array(X), Self._model_array(y), sample_weight)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit(X, y, None)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit(X, y, Self._model_array(sample_weight))
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        comptime if Self.dtype == DType.float64:
            return self.model.predict(rebind[LinearSVR.Input](X))
        else:
            return self.model.predict(Self._model_array(X))

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        var weights = Self._model_weights(sample_weight)
        comptime if Self.dtype == DType.float64:
            return self.model.score(rebind[LinearSVR.Input](X), rebind[LinearSVR.Target](y), weights)
        else:
            return self.model.score(Self._model_array(X), Self._model_array(y), weights)

    def n_features(self) raises -> Int:
        if not self.__sklearn_is_fitted__():
            raise not_fitted_error[LinearSVR]()
        return self.model.n_features_in_

    def selection_importances(self, getter: String = "auto") raises -> LinearSVR.Prediction:
        if getter != "auto" and getter != "coef_":
            raise Error("ValueError: LinearSVR exposes coef_; use a typed adapter for other getters")
        _ = self.n_features()
        return self.model.coef_.copy()

    def importances(self, getter: String) raises -> Self.Input:
        var coefficients = self.selection_importances(getter)
        comptime if Self.dtype == DType.float64:
            return rebind_var[Self.Input](coefficients^)
        else:
            return coefficients.astype[Self.dtype]()

    def feature_importances(self) raises -> Self.Input:
        return self.importances("auto")

    def uses_l1_threshold(self) -> Bool:
        return False
