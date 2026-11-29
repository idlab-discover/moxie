"""Univariate dense imputation. See docs/api.md for native adaptations."""
import numojo as nm
from std.collections import Set
from std.math import isfinite
from std.utils import Variant
from moxie._feature_metadata import FeatureNamesOut
from moxie.base import ConfigurableTransformOutput, LabeledTransformer
from moxie.compose._table import ColumnTable
from moxie.warnings import FitWarning
from moxie.impute._base import Imputer
from moxie.impute._plumbing import MissingValue, missing_mask, FeatureLayout, select_features, append_indicator, validate_matrix, promote_integer_matrix
from moxie.impute._indicator import MissingIndicator, _indicator_mask


def _dropped_feature_warnings(
    retained: List[Int], n_features: Int, names: Optional[List[String]], strategy: String,
) -> List[FitWarning]:
    var warnings = List[FitWarning]()
    if len(retained) == n_features:
        return warnings^
    var dropped = List[String](capacity=n_features - len(retained))
    var next_retained = 0
    for j in range(n_features):
        if next_retained < len(retained) and retained[next_retained] == j:
            next_retained += 1
        elif names:
            dropped.append(names.value()[j].copy())
        else:
            dropped.append(String(j))
    var columns = ", ".join(dropped)
    warnings.append(FitWarning(
        "UserWarning",
        String(t"Skipping features without any observed values: [{columns}]. ")
        + String(t"At least one non-missing value is needed for imputation with strategy='{strategy}'."),
    ))
    return warnings^


trait ColumnStrategy(Copyable, Movable, Deinitable):
    def __init__(out self):
        ...

    def __call__(self, values: nm.NDArray[DType.float64]) raises -> Float64:
        ...


struct NoCallable(ColumnStrategy):
    def __init__(out self):
        pass

    def __call__(self, values: nm.NDArray[DType.float64]) raises -> Float64:
        raise Error("ValueError: callable strategy requires a native ColumnStrategy")


struct SimpleParams[dtype: DType, Callback: ColumnStrategy = NoCallable](Copyable, Movable):
    var missing_values: MissingValue[Self.dtype]
    var strategy: String
    var fill_value: Optional[SIMD[Self.dtype, 1]]
    var copy_input: Bool
    var add_indicator: Bool
    var keep_empty_features: Bool
    var callback: Self.Callback

    def __init__(out self, *, missing_values: MissingValue[Self.dtype] = MissingValue[Self.dtype](), strategy: String = "mean", fill_value: Optional[SIMD[Self.dtype, 1]] = None, copy: Bool = True, add_indicator: Bool = False, keep_empty_features: Bool = False, callback: Self.Callback = Self.Callback()):
        self.missing_values = missing_values.copy()
        self.strategy = strategy
        self.fill_value = fill_value
        self.copy_input = copy
        self.add_indicator = add_indicator
        self.keep_empty_features = keep_empty_features
        self.callback = callback.copy()


struct _LabeledIntegerImputation[dtype: DType](Copyable, Movable):
    """Owned integer or promoted Float64 values with fitted feature names."""

    comptime Values = Variant[nm.NDArray[Self.dtype], nm.NDArray[DType.float64]]
    var values: Self.Values
    var names: List[String]

    def __init__(out self, var values: Self.Values, var names: List[String]) raises:
        var width = (
            values[nm.NDArray[Self.dtype]].shape[1]
            if values.isa[nm.NDArray[Self.dtype]]()
            else values[nm.NDArray[DType.float64]].shape[1]
        )
        if len(names) != width:
            raise Error("ValueError: column names must match the matrix width")
        var seen = Set[String]()
        for name in names:
            if name in seen:
                raise Error("ValueError: native column names must be unique")
            seen.add(name.copy())
        self.values = values^
        self.names = names^


struct SimpleImputer[
    dtype: DType = DType.float64,
    Callback: ColumnStrategy = NoCallable,
    Result: Copyable = nm.NDArray[dtype],
    Table: Copyable = ColumnTable[dtype],
](
    Imputer,
    FeatureNamesOut,
    LabeledTransformer,
    ConfigurableTransformOutput,
    Copyable,
    Movable,
):
    comptime Params = SimpleParams[Self.dtype, Self.Callback]
    comptime Input = nm.NDArray[Self.dtype]
    comptime Target = nm.NDArray[Self.dtype]
    comptime _floating = Self.dtype == DType.float32 or Self.dtype == DType.float64
    comptime Transformed = Self.Result
    comptime _DenseTable = ColumnTable[Self.dtype]
    comptime LabeledOutput = Self.Table
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    comptime ConstantStatistics = List[Optional[SIMD[Self.dtype, 1]]]
    comptime Statistics = Variant[
        nm.NDArray[DType.float64], nm.NDArray[DType.float32], Self.ConstantStatistics,
    ]
    var _params: Self.Params
    var _table_output: Bool
    var _layout: FeatureLayout
    var statistics_: nm.NDArray[DType.float64]
    var indicator_: Optional[MissingIndicator[Self.dtype]]
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var fit_warnings: List[FitWarning]

    def __init__(out self, *, missing_values: MissingValue[Self.dtype] = MissingValue[Self.dtype](), strategy: String = "mean", fill_value: Optional[SIMD[Self.dtype, 1]] = None, copy: Bool = True, add_indicator: Bool = False, keep_empty_features: Bool = False, callback: Self.Callback = Self.Callback()) raises:
        comptime assert Self._floating or Self.dtype == DType.int8 or Self.dtype == DType.int16 or Self.dtype == DType.int32 or Self.dtype == DType.int64 or Self.dtype == DType.uint8 or Self.dtype == DType.uint16 or Self.dtype == DType.uint32 or Self.dtype == DType.uint64
        comptime assert Self.Result == (nm.NDArray[Self.dtype] if Self._floating else Variant[nm.NDArray[Self.dtype], nm.NDArray[DType.float64]]), "use IntegerSimpleImputer for integer inputs"
        comptime assert Self.Table == (Self._DenseTable if Self._floating else _LabeledIntegerImputation[Self.dtype]), "use IntegerSimpleImputer for integer inputs"
        self._params = Self.Params(missing_values=missing_values, strategy=strategy, fill_value=fill_value, copy=copy, add_indicator=add_indicator, keep_empty_features=keep_empty_features, callback=callback)
        self._table_output = False
        self._layout = FeatureLayout()
        self.statistics_ = nm.zeros[DType.float64](nm.Shape(0))
        self.indicator_ = None
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.fit_warnings = []

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        var table_output = self._table_output
        self = Self(missing_values=params.missing_values, strategy=params.strategy, fill_value=params.fill_value, copy=params.copy_input, add_indicator=params.add_indicator, keep_empty_features=params.keep_empty_features, callback=params.callback)
        self._table_output = table_output
        return self

    def _updated_params(self, *, missing_values: Optional[MissingValue[Self.dtype]] = None, strategy: Optional[String] = None, copy: Optional[Bool] = None, add_indicator: Optional[Bool] = None, keep_empty_features: Optional[Bool] = None, callback: Optional[Self.Callback] = None) raises -> Self.Params:
        var params = self.get_params()
        if missing_values:
            params.missing_values = missing_values.value().copy()
        if strategy:
            params.strategy = strategy.value()
        if copy:
            params.copy_input = copy.value()
        if add_indicator:
            params.add_indicator = add_indicator.value()
        if keep_empty_features:
            params.keep_empty_features = keep_empty_features.value()
        if callback:
            params.callback = callback.value().copy()
        return params^

    def set_params[origin: MutOrigin](ref[origin] self, *, missing_values: Optional[MissingValue[Self.dtype]] = None, strategy: Optional[String] = None, copy: Optional[Bool] = None, add_indicator: Optional[Bool] = None, keep_empty_features: Optional[Bool] = None, callback: Optional[Self.Callback] = None) raises -> ref[self] Self:
        return self.set_params(self._updated_params(missing_values=missing_values, strategy=strategy, copy=copy, add_indicator=add_indicator, keep_empty_features=keep_empty_features, callback=callback))

    def set_params[origin: MutOrigin](ref[origin] self, *, fill_value: Optional[SIMD[Self.dtype, 1]], missing_values: Optional[MissingValue[Self.dtype]] = None, strategy: Optional[String] = None, copy: Optional[Bool] = None, add_indicator: Optional[Bool] = None, keep_empty_features: Optional[Bool] = None, callback: Optional[Self.Callback] = None) raises -> ref[self] Self:
        # A required keyword distinguishes clearing the fill from leaving it alone.
        var params = self._updated_params(missing_values=missing_values, strategy=strategy, copy=copy, add_indicator=add_indicator, keep_empty_features=keep_empty_features, callback=callback)
        params.fill_value = fill_value
        return self.set_params(params)

    def __sklearn_clone__(self) raises -> Self:
        var result = Self(callback=self._params.callback)
        _ = result.set_params(self._params)
        result._table_output = self._table_output
        return result^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._layout.state.is_fitted()

    def get_statistics(self) raises -> Self.Statistics:
        """Return an owned snapshot with the fitted strategy's native dtype."""
        self._layout.state.check_features(self.n_features_in_)
        if self._params.strategy == "constant":
            var constants = Self.ConstantStatistics(capacity=self.n_features_in_)
            for _ in range(self.n_features_in_):
                constants.append(None)
            var fill = self._params.fill_value.or_else(SIMD[Self.dtype, 1](0))
            for j in self._layout.retained_features:
                constants[j] = Optional(fill)
            return Self.Statistics(constants^)
        comptime if Self.dtype == DType.float32:
            if self._params.strategy == "median":
                return Self.Statistics(self.statistics_.astype[DType.float32]())
        return Self.Statistics(self.statistics_.copy())

    def _promote_integer_input(self, X: Self.Input) raises -> nm.NDArray[DType.float64]:
        validate_matrix(X)
        # Pinned astype traverses physical storage, not arbitrary strides.
        # Materialize logical row order with NuMojo before casting a view.
        if X.is_c_contiguous():
            return X.astype[DType.float64]()
        return X.contiguous().astype[DType.float64]()

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self._fit(X, y)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self._DenseTable,
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self where Self._floating:
        """Fit from numeric table columns and retain their names."""
        self.fit_named(X._numeric_input(), X.schema().names, y)
        return self

    def _fit(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        names: Optional[List[String]] = None,
    ) raises:
        var strategy = self._params.strategy
        if strategy != "mean" and strategy != "median" and strategy != "most_frequent" and strategy != "constant" and strategy != "callable":
            raise Error("ValueError: unknown imputation strategy")
        comptime if not Self._floating:
            if strategy == "mean" or strategy == "median" or strategy == "callable":
                # sklearn validates these strategies as Float64 BEFORE masking.
                # Reuse the floating estimator, including rounded-marker semantics.
                var marker = MissingValue[DType.float64]()
                if not self._params.missing_values.is_nan:
                    marker = MissingValue[DType.float64](Float64(self._params.missing_values.value))
                var promoted = self._promote_integer_input(X)
                var model = SimpleImputer[DType.float64, Self.Callback](missing_values=marker, strategy=strategy, copy=self._params.copy_input, add_indicator=self._params.add_indicator, keep_empty_features=self._params.keep_empty_features, callback=self._params.callback)
                model._fit(promoted, names=names)
                var indicator: Optional[MissingIndicator[Self.dtype]] = None
                if self._params.add_indicator:
                    var next_indicator = MissingIndicator[Self.dtype](missing_values=self._params.missing_values, error_on_new=False)
                    next_indicator.fit_mask(missing_mask(promoted, marker))
                    indicator = next_indicator^
                self.statistics_ = model.statistics_.copy()
                self._layout = model._layout.copy()
                self.indicator_ = indicator^
                self.n_features_in_ = X.shape[1]
                self.feature_names_in_ = names.copy()
                self.fit_warnings = model.fit_warnings.copy()
                return
        var mask = _indicator_mask(X, self._params.missing_values)
        var layout = FeatureLayout()
        layout.fit(mask, keep_empty_features=self._params.keep_empty_features, error_on_new=False)
        var statistics = nm.zeros[DType.float64](nm.Shape(X.shape[1]))
        var retained = List[Int]()
        for j in range(X.shape[1]):
            var count = 0
            for i in range(X.shape[0]):
                count += Int(not mask.unsafe_get(i * X.shape[1] + j))
            var value = Float64("nan")
            if strategy == "callable":
                var values = nm.zeros[DType.float64](nm.Shape(count))
                var k = 0
                for i in range(X.shape[0]):
                    if not mask.unsafe_get(i * X.shape[1] + j):
                        values.unsafe_set(k, Float64(X.unsafe_get(i * Int(X.strides[0]) + j * Int(X.strides[1]))))
                        k += 1
                value = self._params.callback(values)
            elif count == 0:
                if self._params.keep_empty_features:
                    value = 0
                    if strategy == "constant":
                        value = Float64((self._params.fill_value.value() if self._params.fill_value else SIMD[Self.dtype, 1](0)))
            elif strategy == "constant":
                value = Float64((self._params.fill_value.value() if self._params.fill_value else SIMD[Self.dtype, 1](0)))
            else:
                var values = nm.zeros[Self.dtype](nm.Shape(count))
                var k = 0
                for i in range(X.shape[0]):
                    if not mask.unsafe_get(i * X.shape[1] + j):
                        values.unsafe_set(k, X.unsafe_get(i * Int(X.strides[0]) + j * Int(X.strides[1])))
                        k += 1
                if strategy == "mean":
                    value = Float64(nm.sum(values)) / Float64(count)
                    # np.ma.mean masks a nonfinite quotient (including overflow).
                    if not isfinite(value):
                        value = Float64(0) if self._params.keep_empty_features else Float64("nan")
                elif strategy == "median":
                    value = Float64(nm.median[returned_dtype=Self.dtype](values))
                else:
                    var ordered = nm.sort(values)
                    var best = 0
                    var run = 0
                    var previous = ordered.unsafe_get(0)
                    for k in range(count):
                        var current = ordered.unsafe_get(k)
                        if current == previous:
                            run += 1
                        else:
                            run = 1
                        if run > best:
                            best = run
                            value = Float64(current)
                        previous = current
            statistics.unsafe_set(j, value)
            if self._params.keep_empty_features or value == value:
                retained.append(j)
        layout.set_retained(retained)
        var indicator: Optional[MissingIndicator[Self.dtype]] = None
        if self._params.add_indicator:
            var next_indicator = MissingIndicator[Self.dtype](missing_values=self._params.missing_values, error_on_new=False)
            next_indicator.fit_mask(mask)
            indicator = next_indicator^
        var warnings = _dropped_feature_warnings(retained, X.shape[1], names, strategy)
        self.statistics_ = statistics^
        self.indicator_ = indicator^
        self.n_features_in_ = X.shape[1]
        self._layout = layout^
        self.feature_names_in_ = names.copy()
        self.fit_warnings = warnings^

    def fit_named(mut self, X: Self.Input, feature_names: List[String], y: Optional[Self.Target] = None) raises:
        if X.ndim != 2 or len(feature_names) != X.shape[1]:
            raise Error("ValueError: feature_names length mismatch")
        self._fit(X, y, Optional(feature_names.copy()))

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        comptime if Self._floating:
            return rebind_var[Self.Transformed](self._transform(X))
        else:
            if self._params.strategy == "mean" or self._params.strategy == "median" or self._params.strategy == "callable":
                return rebind_var[Self.Transformed](Variant[nm.NDArray[Self.dtype], nm.NDArray[DType.float64]](self._transform(self._promote_integer_input(X))))
            return rebind_var[Self.Transformed](Variant[nm.NDArray[Self.dtype], nm.NDArray[DType.float64]](self._transform(X)))

    def transform(self, X: Self._DenseTable) raises -> Self.Transformed where Self._floating:
        """Impute numeric table columns after checking fitted names in order."""
        self._layout.state.check_features(self.n_features_in_)
        if self.feature_names_in_ and X.schema().names != self.feature_names_in_.value():
            raise Error("ValueError: input_features differ from fitted names")
        return self.transform(X._numeric_input())

    def transform[output_dtype: DType](self, X: nm.NDArray[output_dtype]) raises -> nm.NDArray[output_dtype]:
        comptime assert Self._floating, "cross-dtype transform is supported only for floating estimators"
        comptime assert output_dtype == DType.float32 or output_dtype == DType.float64
        return self._transform(X)

    def transform_inplace(self, mut X: Self.Input) raises where Self._floating:
        """Replace missing values in a writable array without changing its shape."""
        self._layout.state.check_features(X.shape[1] if X.ndim == 2 else 0)
        if self._params.add_indicator or len(self._layout.retained_features) != X.shape[1]:
            raise Error("ValueError: in-place imputation requires all features retained and add_indicator=False")
        if not X.flags.WRITEABLE:
            raise Error("ValueError: in-place operation requires a writable array; no fallback copy is made")
        var mask = self._transform_mask(X)
        self._fill_missing(X, mask)

    def _transform_mask[output_dtype: DType](
        self, X: nm.NDArray[output_dtype],
    ) raises -> nm.NDArray[DType.bool]:
        var marker = MissingValue[output_dtype]()
        if not self._params.missing_values.is_nan:
            marker = MissingValue[output_dtype](self._params.missing_values.value.cast[output_dtype]())
        return _indicator_mask(X, marker)

    def _transform[output_dtype: DType](self, X: nm.NDArray[output_dtype]) raises -> nm.NDArray[output_dtype]:
        self._layout.state.check_features(X.shape[1] if X.ndim == 2 else 0)
        var mask = self._transform_mask(X)
        var result = select_features(X, self._layout.retained_features)
        self._fill_missing(result, mask)
        if self._params.add_indicator:
            return append_indicator(result, mask, self._layout)
        return result^

    def _fill_missing[output_dtype: DType](
        self, mut result: nm.NDArray[output_dtype], mask: nm.NDArray[DType.bool],
    ) raises:
        for i in range(result.shape[0]):
            for k in range(len(self._layout.retained_features)):
                var j = self._layout.retained_features[k]
                if mask.unsafe_get(i * mask.shape[1] + j):
                    var offset = i * Int(result.strides[0]) + k * Int(result.strides[1])
                    comptime if not Self._floating and output_dtype == Self.dtype:
                        if self._params.strategy == "constant":
                            # Do not round a 64-bit constant through Float64 statistics.
                            result.unsafe_set(offset, (self._params.fill_value.value() if self._params.fill_value else SIMD[Self.dtype, 1](0)).cast[output_dtype]())
                            continue
                        # Float64 mode statistics can round beyond the integer range.
                        # Reject undefined native float-to-int casts explicitly.
                        var value = self.statistics_.unsafe_get(j)
                        comptime if output_dtype == DType.int64:
                            if value >= Float64(9223372036854775808):
                                raise Error("ValueError: mode statistic is outside Int64 range after Float64 rounding")
                        comptime if output_dtype == DType.uint64:
                            if value >= Float64(18446744073709551616):
                                raise Error("ValueError: mode statistic is outside UInt64 range after Float64 rounding")
                    result.unsafe_set(offset, self.statistics_.unsafe_get(j).cast[output_dtype]())

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def fit_transform(
        mut self, X: Self._DenseTable, y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed where Self._floating:
        var values = X._numeric_input()
        self.fit_named(values, X.schema().names, y)
        return self.transform(values)

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        """Return the transformed matrix with fitted or generated column names."""
        return self._label_output(self.transform(X))

    def transform_table(
        self, X: Self._DenseTable,
    ) raises -> Self.LabeledOutput where Self._floating:
        """Transform a numeric table and label the result."""
        return self._label_output(self.transform(X))

    def _label_output(self, var values: Self.Transformed) raises -> Self.LabeledOutput:
        comptime if Self._floating:
            var array = rebind_var[Self.Input](values^)
            return rebind_var[Self.LabeledOutput](Self._DenseTable(array, self.get_feature_names_out()))
        else:
            comptime Labeled = _LabeledIntegerImputation[Self.dtype]
            var arrays = rebind_var[Labeled.Values](values^)
            return rebind_var[Self.LabeledOutput](Labeled(arrays^, self.get_feature_names_out()))

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        """Fit an array and label the transformed columns with generated names."""
        _ = self.fit(X, y)
        return self.transform_table(X)

    def fit_transform_table(
        mut self, X: Self._DenseTable, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput where Self._floating:
        """Fit from a numeric table and label the result."""
        return self._label_output(self.fit_transform(X, y))

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        """Select the container returned by the runtime transform methods."""
        if transform:
            var mode = transform.value()
            if mode != "default" and mode != "table":
                raise Error(t"ValueError: SimpleImputer output must be 'default' or 'table', got '{mode}'")
            self._table_output = mode == "table"
        return self

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        return self._selected_output(self.transform(X))

    def transform_output(self, X: Self._DenseTable) raises -> Self.TransformOutput where Self._floating:
        return self._selected_output(self.transform(X))

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X)

    def fit_transform_output(
        mut self, X: Self._DenseTable, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput where Self._floating:
        return self._selected_output(self.fit_transform(X, y))

    def _promote_boolean_input(
        self, X: nm.NDArray[DType.bool],
    ) raises -> Self.Input where Self.dtype == DType.float64:
        if self._params.strategy == "constant" or self._params.strategy == "most_frequent":
            raise Error("ValueError: Boolean arrays require mean, median or callable imputation")
        return rebind_var[Self.Input](promote_integer_matrix(X))

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: nm.NDArray[DType.bool],
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self where Self.dtype == DType.float64:
        self._fit(self._promote_boolean_input(X), y)
        return self

    def fit_named(
        mut self, X: nm.NDArray[DType.bool], feature_names: List[String],
        y: Optional[Self.Target] = None,
    ) raises where Self.dtype == DType.float64:
        self.fit_named(self._promote_boolean_input(X), feature_names, y)

    def transform(self, X: nm.NDArray[DType.bool]) raises -> Self.Transformed where Self.dtype == DType.float64:
        self._layout.state.check_features(X.shape[1] if X.ndim == 2 else 0)
        return self.transform(self._promote_boolean_input(X))

    def fit_transform(
        mut self, X: nm.NDArray[DType.bool], y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed where Self.dtype == DType.float64:
        return self.fit_transform(self._promote_boolean_input(X), y)

    def transform_table(self, X: nm.NDArray[DType.bool]) raises -> Self.LabeledOutput where Self.dtype == DType.float64:
        return self._label_output(self.transform(X))

    def fit_transform_table(
        mut self, X: nm.NDArray[DType.bool], y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput where Self.dtype == DType.float64:
        return self._label_output(self.fit_transform(X, y))

    def transform_output(self, X: nm.NDArray[DType.bool]) raises -> Self.TransformOutput where Self.dtype == DType.float64:
        return self._selected_output(self.transform(X))

    def fit_transform_output(
        mut self, X: nm.NDArray[DType.bool], y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput where Self.dtype == DType.float64:
        return self._selected_output(self.fit_transform(X, y))

    def _selected_output(self, var values: Self.Transformed) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(self._label_output(values^))
        return Self.TransformOutput(values^)

    def inverse_transform(self, X: Self.Transformed) raises -> nm.NDArray[DType.float64]:
        comptime if Self._floating:
            return self._inverse_transform(rebind[nm.NDArray[Self.dtype]](X))
        else:
            ref arrays = rebind[Variant[nm.NDArray[Self.dtype], nm.NDArray[DType.float64]]](X)
            if arrays.isa[nm.NDArray[Self.dtype]]():
                return self._inverse_transform(arrays[nm.NDArray[Self.dtype]])
            return self._inverse_transform(arrays[nm.NDArray[DType.float64]])

    def _inverse_transform[input_dtype: DType](self, X: nm.NDArray[input_dtype]) raises -> nm.NDArray[DType.float64]:
        self._layout.state.check_features(self.n_features_in_)
        if not self._params.add_indicator:
            raise Error("ValueError: inverse_transform requires add_indicator=True")
        var n_retained = len(self._layout.retained_features)
        if X.ndim != 2:
            raise Error("ValueError: inverse input must be rank 2")
        if X.shape[1] != n_retained + len(self._layout.indicator_features):
            raise Error("ValueError: inverse input width does not match fitted output")
        var result = nm.zeros[DType.float64](nm.Shape(X.shape[0], self.n_features_in_))
        var original_mask = nm.zeros[DType.bool](nm.Shape(X.shape[0], self.n_features_in_))
        for i in range(X.shape[0]):
            for k in range(len(self._layout.indicator_features)):
                var absent = X.unsafe_get(i * Int(X.strides[0]) + (n_retained + k) * Int(X.strides[1])) != 0
                original_mask.unsafe_set(i * self.n_features_in_ + self._layout.indicator_features[k], absent)
        # Follow the pinned inverse's all-indicator-column traversal. A fully
        # flagged retained column can exhaust the original width; fail safely.
        var original = 0
        for k in range(n_retained):
            while True:
                if original >= self.n_features_in_:
                    raise Error(
                        t"IndexError: index {original} is out of bounds for axis 1 with size {self.n_features_in_}"
                    )
                var all_missing = True
                for i in range(X.shape[0]):
                    all_missing = all_missing and original_mask.unsafe_get(i * self.n_features_in_ + original)
                if not all_missing:
                    break
                original += 1
            for i in range(X.shape[0]):
                result.unsafe_set(i * self.n_features_in_ + original, Float64(X.unsafe_get(i * Int(X.strides[0]) + k * Int(X.strides[1]))))
            original += 1
        var missing = Float64(self._params.missing_values.value)
        if self._params.missing_values.is_nan:
            missing = Float64("nan")
        for i in range(X.shape[0] * self.n_features_in_):
            if original_mask.unsafe_get(i):
                result.unsafe_set(i, missing)
        return result^

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        self._layout.state.check_features(self.n_features_in_)
        var names = List[String]()
        if input_features:
            if len(input_features.value()) != self.n_features_in_:
                raise Error("ValueError: input_features length mismatch")
            names = input_features.value().copy()
            if self.feature_names_in_:
                if names != self.feature_names_in_.value():
                    raise Error("ValueError: input_features differ from fitted names")
        elif self.feature_names_in_:
            names = self.feature_names_in_.value().copy()
        else:
            for j in range(self.n_features_in_):
                names.append("x" + String(j))
        var result = List[String]()
        for j in range(self.n_features_in_):
            if self.statistics_.unsafe_get(j) == self.statistics_.unsafe_get(j):
                result.append(names[j])
        if self._params.add_indicator:
            for j in self._layout.indicator_features:
                result.append("missingindicator_" + names[j])
        return result^


comptime IntegerSimpleImputer[dtype: DType, Callback: ColumnStrategy = NoCallable] = SimpleImputer[
    dtype, Callback, _LabeledIntegerImputation[dtype].Values, _LabeledIntegerImputation[dtype],
]
