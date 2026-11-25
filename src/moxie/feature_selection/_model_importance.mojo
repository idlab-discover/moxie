# Adapted from scikit-learn; SPDX-License-Identifier: BSD-3-Clause
"""Typed model access and shared feature-importance aggregation."""
import numojo as nm
from std.math import isfinite, isnan, inf, floor, sqrt
from moxie.base import (
    BaseEstimator, FeatureImportancesProvider, SupervisedEstimator, WeightedSupervisedEstimator,
)
from moxie._dense import sum_axis2d
from ._contracts import ImportanceProvider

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
        """Return the raw importances for SelectFromModel in their selection dtype."""
        comptime assert Self.selection_importance_dtype == Self.dtype, (
            "override selection_importances when selection and input dtypes differ"
        )
        return rebind_var[nm.NDArray[Self.selection_importance_dtype]](self.importances(getter))


struct DenseFeatureImportance[
    E: FeatureImportancesProvider & SupervisedEstimator & Copyable & Deinitable,
    dt: DType,
    allow_nan: Bool = False,
](SelectionEstimator) where conforms_to(E.Target, Copyable & Deinitable):
    """Adapt a supervised dense estimator with a fitted importance vector."""

    comptime dtype = Self.dt
    comptime Input = nm.NDArray[Self.dtype]
    comptime Target: Copyable & Deinitable = Self.E.Target
    comptime Params = Self.E.Params
    comptime _Float64Vector = nm.NDArray[DType.float64]
    comptime selection_importance_dtype = Self.dtype if Self.E.FeatureImportances == Self.Input else DType.float64

    var model: Self.E

    def __init__(out self, var model: Self.E):
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        comptime assert Self.E.Input == Self.Input, "selector and model input dtypes must match"
        comptime assert Self.E.FeatureImportances == Self.Input or Self.E.FeatureImportances == Self._Float64Vector, (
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
        ref features = rebind[Self.E.Input](X)
        if sample_weight:
            ref weights = sample_weight.value()
            comptime if conforms_to(Self.E, WeightedSupervisedEstimator):
                comptime if Self.E.SampleWeight == Self.Input:
                    _ = self.model.fit(
                        features, target, sample_weight=rebind[Self.E.SampleWeight](weights),
                    )
                    return
                elif Self.E.SampleWeight == Self._Float64Vector:
                    var wide = Self._cast[DType.float64](weights)
                    _ = self.model.fit(
                        features, target, sample_weight=rebind[Self.E.SampleWeight](wide),
                    )
                    return
            raise Error("ValueError: model does not support dense selector sample weights")
        _ = self.model.fit(features, target)

    @staticmethod
    def _cast[source: DType, //, target: DType](values: nm.NDArray[source]) raises -> nm.NDArray[target]:
        if values.is_c_contiguous():
            return values.astype[target]()
        return values.contiguous().astype[target]()

    def selection_importances(self, getter: String = "auto") raises -> nm.NDArray[Self.selection_importance_dtype]:
        if getter != "auto" and getter != "feature_importances_":
            raise Error("ValueError: unsupported importance_getter; use a typed estimator adapter")
        var values = self.model.get_feature_importances()
        var vector = rebind_var[nm.NDArray[Self.selection_importance_dtype]](values^)
        if vector.ndim != 1:
            raise Error("ValueError: expected a rank-one feature importance vector")
        return vector^

    def feature_importances(self) raises -> Self.Input:
        var values = self.selection_importances()
        comptime if Self.selection_importance_dtype == Self.dtype:
            return rebind_var[Self.Input](values^)
        else:
            return Self._cast[Self.dtype](values)

    def n_features(self) raises -> Int:
        return self.selection_importances().shape[0]

    def uses_l1_threshold(self) -> Bool:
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
