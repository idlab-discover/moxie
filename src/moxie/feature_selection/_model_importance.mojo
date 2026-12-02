# Adapted from scikit-learn; SPDX-License-Identifier: BSD-3-Clause
"""Typed model access and shared feature-importance aggregation."""
import numojo as nm
from std.iter import downcast
from std.math import isfinite, isnan, inf, floor, sqrt
from moxie.base import (
    SampleWeightEstimator,
    BaseEstimator, ClassifierClasses, ClassifierMixin, DecisionFunction,
    FeatureImportancesProvider, LogProbabilityPredictor, NumericClassifierClasses, Predictor,
    ProbabilityAvailability, ProbabilityPredictor, RegressorMixin, SupervisedEstimator, SupervisedScorer,
    WeightedSupervisedEstimator,
)
from moxie.utils.extmath import sum_axis2d
from ._contracts import ImportanceProvider
from moxie.utils.validation import not_fitted_error

trait SelectionEstimator(BaseEstimator, ImportanceProvider, Copyable, Deinitable):
    """A real estimator adapter; numerical fitting belongs to the wrapped model."""
    comptime Target: Copyable & Deinitable
    comptime selection_importance_dtype: DType = Self.dtype
    def fit_selection(mut self, X: nm.NDArray[Self.dtype], y: Optional[Self.Target], sample_weight: Optional[nm.NDArray[Self.dtype]]) raises:
        ...
    def n_features(self) raises -> Int:
        ...
    def uses_l1_threshold(self) -> Bool:
        ...
    def allows_nan(self) -> Bool:
        return False
    def importances(self, getter: String) raises -> nm.NDArray[Self.dtype]:
        if getter != "auto" and getter != "feature_importances_":
            raise Error("ValueError: unsupported importance_getter; use a typed estimator adapter")
        return self.feature_importances()

    def selection_importances(self, getter: String) raises -> nm.NDArray[Self.selection_importance_dtype]:
        """Return raw importances in the dtype used for feature selection."""
        comptime assert Self.selection_importance_dtype == Self.dtype, (
            "override selection_importances when selection and input dtypes differ"
        )
        return rebind_var[nm.NDArray[Self.selection_importance_dtype]](self.importances(getter))


def _provider_dtype[E: SupervisedEstimator, dt: DType]() -> DType:
    comptime if conforms_to(E, FeatureImportancesProvider):
        comptime Provider = downcast[E, FeatureImportancesProvider]
        return dt if Provider.FeatureImportances == nm.NDArray[dt] else DType.float64
    else:
        return dt


struct DenseFeatureImportance[
    E: SupervisedEstimator & Copyable & Deinitable,
    dt: DType,
    allow_nan: Bool = False,
    coefficient_dtype: DType = dt,
    coefficients: Optional[def(E) thin raises -> nm.NDArray[coefficient_dtype]] = None,
    l1_default: Optional[def(E) thin -> Bool] = None,
    promote_float32_input: Bool = False,
](
    SelectionEstimator,
    SupervisedEstimator,
    WeightedSupervisedEstimator where conforms_to(E, WeightedSupervisedEstimator),
    SampleWeightEstimator where conforms_to(E, SampleWeightEstimator),
    SupervisedScorer where conforms_to(E, SupervisedScorer),
    Predictor where conforms_to(E, Predictor),
    ClassifierMixin where conforms_to(E, ClassifierMixin),
    ClassifierClasses where conforms_to(E, ClassifierClasses),
    NumericClassifierClasses where conforms_to(E, NumericClassifierClasses),
    SelectionClassLabels where conforms_to(E, ClassifierClasses),
    RegressorMixin where conforms_to(E, RegressorMixin),
    ProbabilityAvailability where conforms_to(E, ProbabilityAvailability),
    ProbabilityPredictor where conforms_to(E, ProbabilityPredictor),
    LogProbabilityPredictor where conforms_to(E, LogProbabilityPredictor),
    DecisionFunction where conforms_to(E, DecisionFunction),
) where conforms_to(E.Target, Copyable & Deinitable):
    """Adapt a supervised dense estimator with fitted importances or coefficients.

    Opt into promote_float32_input for Float32 features with a Float64 model.
    The selector keeps its own input dtype and uses the fitted importance dtype.
    """

    comptime dtype = Self.dt
    comptime Input = nm.NDArray[Self.dtype]
    comptime _promote_input = Self.promote_float32_input and Self.dtype == DType.float32
    comptime Target: Copyable & Deinitable = Self.E.Target
    comptime Params = Self.E.Params
    comptime SampleWeight = Self.Input
    comptime Prediction where conforms_to(Self.E, Predictor) = Self.E.Prediction
    comptime Probabilities where conforms_to(Self.E, ProbabilityPredictor) = Self.E.Probabilities
    comptime Decision where conforms_to(Self.E, DecisionFunction) = Self.E.Decision
    comptime Classes where conforms_to(Self.E, ClassifierClasses) = Self.Target
    comptime ClassLabelDType where conforms_to(
        Self.E, NumericClassifierClasses
    ) = Self.E.ClassLabelDType
    comptime _Float64Vector = nm.NDArray[DType.float64]
    comptime selection_importance_dtype = (
        Self.coefficient_dtype if Self.coefficients else _provider_dtype[Self.E, Self.dtype]()
    )

    var model: Self.E

    def __init__(out self, var model: Self.E):
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        comptime if Self._promote_input:
            comptime assert Self.E.Input == Self._Float64Vector, "promoted features require a Float64 model"
        else:
            comptime assert Self.E.Input == Self.Input, "selector and model input dtypes must match"
        comptime if Self.coefficients:
            comptime assert Self.coefficient_dtype == Self.dtype or Self.coefficient_dtype == DType.float64, (
                "expected dense coefficients of the input dtype or Float64"
            )
        else:
            comptime assert conforms_to(Self.E, FeatureImportancesProvider), (
                "provide a typed coefficient accessor or a FeatureImportancesProvider model"
            )
            comptime Provider = downcast[Self.E, FeatureImportancesProvider]
            comptime assert Provider.FeatureImportances == Self.Input or Provider.FeatureImportances == Self._Float64Vector, (
                "expected dense importances of the input dtype or Float64"
            )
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
        sample_weight: Optional[Self.Input],
    ) raises:
        if not y:
            raise Error("ValueError: supervised feature importance requires y")
        ref target = y.value()
        if sample_weight:
            comptime if conforms_to(Self.E, WeightedSupervisedEstimator):
                _ = self.fit(X, target, sample_weight=sample_weight.value())
                return
            raise Error("ValueError: model does not support dense selector sample weights")
        _ = self.fit(X, target)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        comptime if Self._promote_input:
            _ = self.model.fit(rebind[Self.E.Input](Self._wide_features(X)), y)
        else:
            _ = self.model.fit(rebind[Self.E.Input](X), y)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedSupervisedEstimator):
        comptime if Self._promote_input:
            self._fit_weighted(rebind[Self.E.Input](Self._wide_features(X)), y, sample_weight)
        else:
            self._fit_weighted(rebind[Self.E.Input](X), y, sample_weight)
        return self

    def _fit_weighted(
        mut self, features: Self.E.Input, y: Self.Target, sample_weight: Self.SampleWeight,
    ) raises where conforms_to(Self.E, WeightedSupervisedEstimator):
        comptime if Self.E.SampleWeight == Self.Input:
            _ = self.model.fit(
                features, y, sample_weight=rebind[Self.E.SampleWeight](sample_weight),
            )
        elif Self.E.SampleWeight == Self._Float64Vector:
            var wide = Self._cast[DType.float64](sample_weight)
            _ = self.model.fit(
                features, y, sample_weight=rebind[Self.E.SampleWeight](wide),
            )
        else:
            raise Error("ValueError: model does not support dense selector sample weights")

    def predict(self, X: Self.Input) raises -> Self.Prediction where conforms_to(Self.E, Predictor):
        comptime if Self._promote_input:
            return self.model.predict(rebind[Self.E.Input](Self._wide_features(X)))
        else:
            return self.model.predict(rebind[Self.E.Input](X))

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64 where conforms_to(Self.E, SupervisedScorer):
        comptime if Self._promote_input:
            return self._score(rebind[Self.E.Input](Self._wide_features(X)), y, sample_weight)
        else:
            return self._score(rebind[Self.E.Input](X), y, sample_weight)

    def _score(
        self, features: Self.E.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
    ) raises -> Float64 where conforms_to(Self.E, SupervisedScorer):
        comptime if Self.E.SampleWeight == Self.Input:
            return self.model.score(features, y, rebind[Optional[Self.E.SampleWeight]](sample_weight))
        elif Self.E.SampleWeight == Self._Float64Vector:
            var wide: Optional[Self._Float64Vector] = None
            if sample_weight:
                wide = Self._cast[DType.float64](sample_weight.value())
            return self.model.score(features, y, rebind[Optional[Self.E.SampleWeight]](wide))
        elif conforms_to(Self.E.SampleWeight, Deinitable):
            if sample_weight:
                raise Error("ValueError: model does not support dense selector score weights")
            comptime Weight = downcast[Self.E.SampleWeight, Deinitable]
            var empty: Optional[Weight] = None
            return self.model.score(features, y, rebind[Optional[Self.E.SampleWeight]](empty))
        else:
            raise Error("ValueError: model score weights require a deinitializable type")

    def has_predict_proba(self) raises -> Bool where conforms_to(Self.E, ProbabilityAvailability):
        return self.model.has_predict_proba()

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.E, ProbabilityPredictor):
        comptime if Self._promote_input:
            return self.model.predict_proba(rebind[Self.E.Input](Self._wide_features(X)))
        else:
            return self.model.predict_proba(rebind[Self.E.Input](X))

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.E, LogProbabilityPredictor):
        comptime if Self._promote_input:
            return self.model.predict_log_proba(rebind[Self.E.Input](Self._wide_features(X)))
        else:
            return self.model.predict_log_proba(rebind[Self.E.Input](X))

    def decision_function(self, X: Self.Input) raises -> Self.Decision where conforms_to(Self.E, DecisionFunction):
        comptime if Self._promote_input:
            return self.model.decision_function(rebind[Self.E.Input](Self._wide_features(X)))
        else:
            return self.model.decision_function(rebind[Self.E.Input](X))

    def classes_(self) raises -> Self.Classes where conforms_to(Self.E, ClassifierClasses):
        return self.get_classes()

    def get_classes(self) raises -> Self.Target where conforms_to(Self.E, ClassifierClasses):
        return self.model.get_classes()

    @staticmethod
    def _wide_features(X: Self.Input) raises -> Self._Float64Vector:
        return Self._cast[DType.float64](X)

    @staticmethod
    def _cast[source: DType, //, target: DType](values: nm.NDArray[source]) raises -> nm.NDArray[target]:
        # NuMojo astype reads linear offsets, so materialize strided inputs first.
        if values.is_c_contiguous():
            return values.astype[target]()
        return values.contiguous().astype[target]()

    def selection_importances(self, getter: String = "auto") raises -> nm.NDArray[Self.selection_importance_dtype]:
        comptime if Self.coefficients:
            comptime coefficients = Self.coefficients.value()
            if getter != "auto" and getter != "coef_":
                raise Error("ValueError: coefficient adapter expects auto or coef_")
            if not self.__sklearn_is_fitted__():
                raise not_fitted_error[Self.E]()
            var values = coefficients(self.model)
            if values.ndim != 1 and values.ndim != 2:
                raise Error("ValueError: expected a coefficient vector or matrix")
            return rebind_var[nm.NDArray[Self.selection_importance_dtype]](values^)
        else:
            if getter != "auto" and getter != "feature_importances_":
                raise Error("ValueError: unsupported importance_getter; use a typed estimator adapter")
            comptime Provider = downcast[Self.E, FeatureImportancesProvider]
            var values = rebind[Provider](self.model).get_feature_importances()
            var vector = rebind_var[nm.NDArray[Self.selection_importance_dtype]](values^)
            if vector.ndim != 1:
                raise Error("ValueError: expected a rank-one feature importance vector")
            return vector^

    def importances(self, getter: String) raises -> Self.Input:
        var values = self.selection_importances(getter)
        comptime if Self.selection_importance_dtype == Self.dtype:
            return rebind_var[Self.Input](values^)
        else:
            return Self._cast[Self.dtype](values)

    def feature_importances(self) raises -> Self.Input:
        return self.importances("auto")

    def n_features(self) raises -> Int:
        var values = self.selection_importances()
        return values.shape[values.ndim - 1]

    def uses_l1_threshold(self) -> Bool:
        comptime if Self.l1_default:
            comptime l1_default = Self.l1_default.value()
            return l1_default(self.model)
        return False

    def allows_nan(self) -> Bool:
        return Self.allow_nan


trait IncrementalSelectionEstimator(SelectionEstimator):
    """Optional incremental fitting; update arguments belong to each adapter."""
    comptime PartialFitParams: Copyable & Deinitable

    def partial_fit_selection(
        mut self, X: nm.NDArray[Self.dtype], y: Optional[Self.Target],
        params: Optional[Self.PartialFitParams] = None,
    ) raises:
        """Update learned state without resetting it; never emulate with fit."""
        ...


def aggregate_importances[dtype: DType](raw: nm.NDArray[dtype], norm_order: Float64 = 1, square: Bool = False) raises -> nm.NDArray[dtype]:
    comptime assert dtype == DType.float32 or dtype == DType.float64
    if isnan(norm_order) or norm_order == 0 or (isfinite(norm_order) and norm_order != floor(norm_order)):
        raise Error("ValueError: norm_order must be a nonzero integer or infinity")
    if raw.ndim != 1 and raw.ndim != 2:
        raise Error("ValueError: importances must have rank one or two")
    var columns = raw.shape[raw.ndim - 1]
    var rows = 1 if raw.ndim == 1 else raw.shape[0]
    if columns == 0 or rows == 0:
        raise Error("ValueError: importances must be nonempty")
    var values = nm.zeros[dtype](nm.Shape(rows, columns))
    var result = nm.zeros[dtype](nm.Shape(columns))
    for j in range(columns):
        var extreme = SIMD[dtype, 1](0) if norm_order > 0 else inf[dtype]()
        for i in range(rows):
            var offset = j * Int(raw.strides[raw.ndim - 1])
            if raw.ndim == 2:
                offset += i * Int(raw.strides[0])
            var value = abs(raw.unsafe_get(offset))
            if isnan(value):
                extreme = value
            elif not isnan(extreme):
                extreme = max(extreme, value) if norm_order > 0 else min(extreme, value)
            if isnan(value):
                values.unsafe_set(i * columns + j, value)
            elif square:
                values.unsafe_set(i * columns + j, value * value)
            elif raw.ndim == 1:
                values.unsafe_set(j, value)
            elif isfinite(norm_order):
                if value == 0 and norm_order < 0:
                    values.unsafe_set(i * columns + j, inf[dtype]())
                elif norm_order == 1:
                    values.unsafe_set(i * columns + j, value)
                elif norm_order == 2:
                    values.unsafe_set(i * columns + j, value * value)
                elif norm_order == -1:
                    values.unsafe_set(i * columns + j, 1 / value)
                else:
                    values.unsafe_set(i * columns + j, value ** SIMD[dtype, 1](norm_order))
        result.unsafe_set(j, extreme)
    if not square and raw.ndim == 2 and not isfinite(norm_order):
        return result^
    var totals = sum_axis2d(values, 0)
    for j in range(columns):
        var value = totals.unsafe_get(j)
        if raw.ndim == 2 and not square and norm_order != 1 and not isnan(value):
            if norm_order == 2:
                value = sqrt(value)
            elif norm_order == -1:
                value = 1 / value
            else:
                value = value ** SIMD[dtype, 1](1 / norm_order)
        result.unsafe_set(j, value)
    return result^


trait SelectionClassLabels(SelectionEstimator):
    """Optional owned class-label access for a classifier adapter."""
    comptime Classes: Copyable & Deinitable
    def classes_(self) raises -> Self.Classes:
        ...
