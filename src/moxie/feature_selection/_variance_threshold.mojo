# Adapted from scikit-learn; SPDX-License-Identifier: BSD-3-Clause
"""Dense population-variance selection, allowing missing values during fit."""
import numojo as nm
from moxie._feature_metadata import FeatureNamesOut
from std.math import isnan, isfinite, nan, inf
from std.utils import Variant
from moxie.base import ConfigurableTransformOutput, FitTransformer, LabeledTransformer
from moxie.compose._table import ColumnTable
from ._base import UnsupervisedSelector
from ._selection import SelectionState, SupportResult

@fieldwise_init
struct VarianceThresholdParams(Copyable, Movable):
    var threshold: Float64

def _validate[dtype: DType](X: nm.NDArray[dtype], allow_nan: Bool = True) raises:
    comptime assert dtype == DType.float32 or dtype == DType.float64
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise Error("ValueError: expected nonempty rank-2 X")
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            var value = X.unsafe_get(i * Int(X.strides[0]) + j * Int(X.strides[1]))
            if not isfinite(value) and not (allow_nan and isnan(value)):
                raise Error("ValueError: X contains infinity or disallowed NaN")

struct VarianceThreshold[dtype: DType = DType.float64](
    UnsupervisedSelector, FitTransformer, Copyable, FeatureNamesOut,
    LabeledTransformer, ConfigurableTransformOutput,
):
    comptime Input = nm.NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime Transformed = Self.Input
    comptime LabeledOutput = ColumnTable[Self.dtype]
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    comptime Support = SupportResult
    comptime Params = VarianceThresholdParams
    var threshold: Float64
    var _selection: SelectionState
    var _variances: Optional[nm.NDArray[DType.float64]]
    var _names: List[String]
    var _table_output: Bool

    def __init__(out self, threshold: Float64 = 0.0):
        self.threshold = threshold
        self._selection = SelectionState()
        self._variances = None
        self._names = List[String]()
        self._table_output = False

    def fit[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None) raises -> ref[self] Self:
        self.fit_named(X, y, List[String]())
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self.fit_named(X.values(), y, X.schema().names)
        return self

    def fit_named(mut self, X: Self.Input, y: Optional[Self.Target], names: List[String]) raises:
        if not isfinite(self.threshold) or self.threshold < 0:
            raise Error("ValueError: threshold must be finite and nonnegative")
        _validate(X)
        var variances = nm.zeros[DType.float64](nm.Shape(X.shape[1]))
        var mask = List[Bool]()
        var any_finite_selected = False
        for j in range(X.shape[1]):
            var count = 0
            for i in range(X.shape[0]):
                count += Int(not isnan(X.unsafe_get(i * Int(X.strides[0]) + j * Int(X.strides[1]))))
            var variance = nan[DType.float64]()
            if count > 0:
                var column = nm.zeros[DType.float64](nm.Shape(count, 1))
                var low = inf[DType.float64]()
                var high = -inf[DType.float64]()
                var k = 0
                for i in range(X.shape[0]):
                    var value = Float64(X.unsafe_get(i * Int(X.strides[0]) + j * Int(X.strides[1])))
                    if not isnan(value):
                        column.unsafe_set(k, value)
                        low = min(low, value)
                        high = max(high, value)
                        k += 1
                var mean = nm.sum(column) / Float64(count)
                var centered = column - mean
                var squared = centered * centered
                variance = nm.sum(squared) / Float64(count)
                # np.ptp propagates NaN, so the guard applies only to complete columns.
                if self.threshold == 0 and count == X.shape[0]:
                    var spread = high - low
                    if isnan(variance) or spread < variance:
                        variance = spread
            variances.unsafe_set(j, variance)
            mask.append(variance > self.threshold)
            any_finite_selected = any_finite_selected or (isfinite(variance) and variance > self.threshold)
        if not any_finite_selected:
            raise Error("ValueError: No feature in X meets the variance threshold")
        # Failed fits preserve the previously committed native state.
        self._selection.commit(mask, names)
        self._variances = variances^
        self._names = names.copy()

    def _selected(self) raises -> SelectionState:
        self._selection.check()
        var mask = List[Bool]()
        ref variances = self._variances.value()
        for j in range(variances.shape[0]):
            mask.append(variances.unsafe_get(j) > self.threshold)
        var result = self._selection.copy()
        result.commit(mask, self._names)
        return result^

    def get_support(self, indices: Bool = False) raises -> Self.Support:
        return self._selected().get_support(indices)

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        _validate(X)
        return self._selected().transform(X)

    def inverse_transform(self, X: Self.Transformed) raises -> Self.Input:
        _validate(X, False)
        return self._selected().inverse_transform(X)

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        if transform:
            ref mode = transform.value()
            if mode != "default" and mode != "table":
                raise Error("ValueError: VarianceThreshold output must be 'default' or 'table'")
            self._table_output = mode == "table"
        return self

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        _validate(X)
        var selection = self._selected()
        return Self.LabeledOutput(selection.transform(X), selection.get_feature_names_out())

    def transform_table(self, X: Self.LabeledOutput) raises -> Self.LabeledOutput:
        self._check_table_names(X)
        return self.transform_table(X.values())

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X)

    def fit_transform_table(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X.values())

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(self.transform_table(X))
        return Self.TransformOutput(self.transform(X))

    def transform_output(self, X: Self.LabeledOutput) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(self.transform_table(X))
        self._check_table_names(X)
        return Self.TransformOutput(self.transform(X.values()))

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X)

    def fit_transform_output(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X.values())

    def _check_table_names(self, X: Self.LabeledOutput) raises:
        self._selection.check()
        if len(self._names) != 0 and X.schema().names != self._names:
            raise Error("ValueError: feature names must match feature_names_in_ in order")

    def get_feature_names_out(self, input_features: List[String]) raises -> List[String]:
        return self._selected().get_feature_names_out(input_features)

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        return self._selected().get_feature_names_out(input_features)

    def variances_(self) raises -> nm.NDArray[DType.float64]:
        self._selection.check()
        return self._variances.value().copy()

    def n_features_in_(self) raises -> Int:
        return self._selection.n_features()

    def feature_names_in_(self) raises -> List[String]:
        self._selection.check()
        return self._names.copy()

    def get_params(self, deep: Bool = True) -> Self.Params:
        return Self.Params(self.threshold)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        self.threshold = params.threshold
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, threshold: Float64) raises -> ref[self] Self:
        self.threshold = threshold
        return self

    def __sklearn_clone__(self) -> Self:
        var cloned = Self(self.threshold)
        cloned._table_output = self._table_output
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._selection.is_fitted()
