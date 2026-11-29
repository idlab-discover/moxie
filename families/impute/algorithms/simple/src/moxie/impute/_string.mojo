"""Owned nullable text and simple imputation for string inputs."""
import numojo as nm
from std.collections import Set
from std.utils import Variant
from moxie._categorical import CategoricalColumn, StringCategories, categorical_column
from moxie._feature_metadata import EstimatorClassName, FeatureNamesOut
from moxie.base import (
    ConfigurableTransformOutput, FitTransformer, LabeledTransformer,
    TransformerMixin, UnsupervisedEstimator,
)
from moxie.compose._table import ColumnTable
from moxie.warnings import FitWarning
from moxie.impute._base import Imputer
from moxie.impute._plumbing import FeatureLayout
from moxie.impute._indicator import MissingIndicator, _append_indicator_columns, _indicator_table
from moxie.impute._simple import _dropped_feature_warnings


struct _StringCells[mixed_output: Bool](Copyable, Movable):
    """Rank-two owned cells with an explicit None tag for missingness."""

    comptime Cell = Variant[String, Int] if Self.mixed_output else String
    var _values: List[Optional[Self.Cell]]
    var _rows: Int
    var _columns: Int

    def __init__(
        out self, values: List[Optional[Self.Cell]], rows: Int, columns: Int
    ) raises:
        if rows < 0 or columns < 0:
            raise Error("ValueError: negative string matrix dimension")
        if columns != 0 and rows > len(values) // columns:
            raise Error("ValueError: string matrix shape does not match cells")
        if rows * columns != len(values):
            raise Error("ValueError: string matrix shape does not match cells")
        self._values = values.copy()
        self._rows = rows
        self._columns = columns

    @staticmethod
    def from_strings(values: List[String], rows: Int, columns: Int) raises -> Self:
        var cells = List[Optional[Self.Cell]](capacity=len(values))
        for value in values:
            cells.append(Self._text_cell(value.copy()))
        return Self(cells, rows, columns)

    @staticmethod
    def _text_cell(var value: String) -> Optional[Self.Cell]:
        comptime if Self.mixed_output:
            return Optional[Self.Cell](
                rebind[Self.Cell](Variant[String, Int](value^))
            )
        else:
            return Optional[Self.Cell](rebind[Self.Cell](value^))

    def rows(self) -> Int:
        return self._rows

    def columns(self) -> Int:
        return self._columns

    def values(self) -> List[Optional[Self.Cell]]:
        return self._values.copy()

    def _check_index(self, row: Int, column: Int) raises:
        if row < 0 or row >= self._rows or column < 0 or column >= self._columns:
            raise Error("ValueError: string matrix index out of bounds")

    def get(self, row: Int, column: Int) raises -> Optional[Self.Cell]:
        self._check_index(row, column)
        return self._values[row * self._columns + column].copy()

    def set(mut self, row: Int, column: Int, value: Optional[Self.Cell]) raises:
        self._check_index(row, column)
        self._values[row * self._columns + column] = value.copy()

    def missing_mask(
        self, missing_values: Optional[String] = None
    ) raises -> nm.NDArray[DType.bool] where not Self.mixed_output:
        if self._rows == 0 or self._columns == 0:
            raise Error("ValueError: input must have samples and features")
        var mask = nm.zeros[DType.bool](nm.Shape(self._rows, self._columns))
        for i in range(len(self._values)):
            var absent = not self._values[i]
            if missing_values:
                if absent:
                    raise Error("ValueError: a missing tag is invalid with a string missing_values sentinel")
                absent = rebind[String](self._values[i].value()) == missing_values.value()
            mask.unsafe_set(i, absent)
        return mask^


comptime StringMatrix = _StringCells[False]


def _string_matrix(columns: List[CategoricalColumn[StringCategories]]) raises -> StringMatrix:
    var rows = columns[0].rows() if len(columns) != 0 else 0
    for column in columns:
        if column.rows() != rows:
            raise Error("ValueError: categorical columns must have matching row counts")
    var cells = List[Optional[String]](capacity=rows * len(columns))
    for row in range(rows):
        for column in columns:
            cells.append(column.get(row))
    return StringMatrix(cells, rows, len(columns))


def _string_table_input[dtype: DType](X: ColumnTable[dtype], width: Int) raises -> StringMatrix:
    var indices = List[Int](capacity=width)
    for j in range(width):
        indices.append(j)
    return _string_matrix(X._string_categories(indices))


def _check_string_table_features(
    layout: FeatureLayout, names: List[String], fitted_names: Optional[List[String]],
) raises:
    layout.state.check_features(len(names))
    if fitted_names and names != fitted_names.value():
        raise Error("ValueError: input_features differ from fitted names")


struct _StringResult[mixed_output: Bool](Copyable, Movable):
    """Retained value columns followed logically by Boolean indicator columns."""

    var values: _StringCells[Self.mixed_output]
    var indicators: nm.NDArray[DType.bool]
    var shape: nm.Shape

    def __init__(
        out self,
        var values: _StringCells[Self.mixed_output],
        var indicators: nm.NDArray[DType.bool],
    ) raises:
        if indicators.ndim != 2 or indicators.shape[0] != values.rows():
            raise Error("ValueError: string result and indicators must have matching rows")
        self.shape = nm.Shape(values.rows(), values.columns() + indicators.shape[1])
        self.values = values^
        self.indicators = indicators^


comptime StringImputationResult = _StringResult[False]


struct _LabeledMixedStringImputation(Copyable, Movable):
    """Owned string-or-integer values and Boolean indicators with names."""

    var result: _StringResult[True]
    var names: List[String]

    def __init__(out self, var result: _StringResult[True], var names: List[String]) raises:
        if len(names) != result.shape[1]:
            raise Error("ValueError: column names must match the result width")
        var seen = Set[String]()
        for name in names:
            if name in seen:
                raise Error("ValueError: native column names must be unique")
            seen.add(name.copy())
        self.result = result^
        self.names = names^


struct StringSimpleParams(Copyable, Movable):
    var missing_values: Optional[String]
    var strategy: String
    var fill_value: Optional[String]
    var copy_input: Bool
    var add_indicator: Bool
    var keep_empty_features: Bool

    def __init__(out self, *, missing_values: Optional[String] = None, strategy: String = "mean", fill_value: Optional[String] = None, copy: Bool = True, add_indicator: Bool = False, keep_empty_features: Bool = False):
        self.missing_values = missing_values.copy()
        self.strategy = strategy.copy()
        self.fill_value = fill_value.copy()
        self.copy_input = copy
        self.add_indicator = add_indicator
        self.keep_empty_features = keep_empty_features


struct _StringSimpleImputer[mixed_output: Bool](
    Imputer, Copyable, Movable, LabeledTransformer, ConfigurableTransformOutput,
):
    """Impute strings, with opt-in typed support for numeric zero fills."""

    comptime Params = StringSimpleParams
    comptime Input = StringMatrix
    comptime Target = StringMatrix
    comptime Values = _StringCells[Self.mixed_output]
    comptime Transformed = _StringResult[Self.mixed_output]
    comptime LabeledOutput = _LabeledMixedStringImputation if Self.mixed_output else ColumnTable[DType.float64]
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    var _params: Self.Params
    var _table_output: Bool
    var _layout: FeatureLayout
    var statistics_: List[Optional[Self.Values.Cell]]
    var indicator_: Optional[MissingIndicator[DType.float64]]
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var fit_warnings: List[FitWarning]

    def __init__(out self, *, missing_values: Optional[String] = None, strategy: String = "mean", fill_value: Optional[String] = None, copy: Bool = True, add_indicator: Bool = False, keep_empty_features: Bool = False):
        self._params = Self.Params(missing_values=missing_values, strategy=strategy, fill_value=fill_value, copy=copy, add_indicator=add_indicator, keep_empty_features=keep_empty_features)
        self._table_output = False
        self._layout = FeatureLayout()
        self.statistics_ = []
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
        self = Self(missing_values=params.missing_values, strategy=params.strategy, fill_value=params.fill_value, copy=params.copy_input, add_indicator=params.add_indicator, keep_empty_features=params.keep_empty_features)
        self._table_output = table_output
        return self

    def _updated_params(self, *, strategy: Optional[String] = None, copy: Optional[Bool] = None, add_indicator: Optional[Bool] = None, keep_empty_features: Optional[Bool] = None) raises -> Self.Params:
        var params = self.get_params()
        if strategy:
            params.strategy = strategy.value().copy()
        if copy:
            params.copy_input = copy.value()
        if add_indicator:
            params.add_indicator = add_indicator.value()
        if keep_empty_features:
            params.keep_empty_features = keep_empty_features.value()
        return params^

    def set_params[origin: MutOrigin](ref[origin] self, *, strategy: Optional[String] = None, copy: Optional[Bool] = None, add_indicator: Optional[Bool] = None, keep_empty_features: Optional[Bool] = None) raises -> ref[self] Self:
        return self.set_params(self._updated_params(strategy=strategy, copy=copy, add_indicator=add_indicator, keep_empty_features=keep_empty_features))

    def set_params[origin: MutOrigin](ref[origin] self, *, fill_value: Optional[String], strategy: Optional[String] = None, copy: Optional[Bool] = None, add_indicator: Optional[Bool] = None, keep_empty_features: Optional[Bool] = None) raises -> ref[self] Self:
        var params = self._updated_params(strategy=strategy, copy=copy, add_indicator=add_indicator, keep_empty_features=keep_empty_features)
        params.fill_value = fill_value.copy()
        return self.set_params(params)

    def set_params[origin: MutOrigin](ref[origin] self, *, missing_values: Optional[String], strategy: Optional[String] = None, copy: Optional[Bool] = None, add_indicator: Optional[Bool] = None, keep_empty_features: Optional[Bool] = None) raises -> ref[self] Self:
        var params = self._updated_params(strategy=strategy, copy=copy, add_indicator=add_indicator, keep_empty_features=keep_empty_features)
        params.missing_values = missing_values.copy()
        return self.set_params(params)

    def set_params[origin: MutOrigin](ref[origin] self, *, fill_value: Optional[String], missing_values: Optional[String], strategy: Optional[String] = None, copy: Optional[Bool] = None, add_indicator: Optional[Bool] = None, keep_empty_features: Optional[Bool] = None) raises -> ref[self] Self:
        var params = self._updated_params(strategy=strategy, copy=copy, add_indicator=add_indicator, keep_empty_features=keep_empty_features)
        params.fill_value = fill_value.copy()
        params.missing_values = missing_values.copy()
        return self.set_params(params)

    def __sklearn_clone__(self) raises -> Self:
        var result = Self()
        _ = result.set_params(self._params)
        result._table_output = self._table_output
        return result^

    def as_categorical(
        self,
    ) raises -> CategoricalStringImputer where not Self.mixed_output:
        """Copy this configuration into an unfitted categorical pipeline stage."""
        return CategoricalStringImputer(rebind[StringSimpleImputer](self))

    def __sklearn_is_fitted__(self) -> Bool:
        return self._layout.state.is_fitted()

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

    def fit[dtype: DType, origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[dtype],
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        _ = self._fit_table_input(X, y)
        return self

    def _fit_table_input[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Optional[Self.Target],
    ) raises -> StringMatrix:
        var names = X.schema().names.copy()
        var matrix = _string_table_input(X, len(names))
        self._fit(matrix, y, Optional(names^))
        return matrix^

    def _fit(
        mut self, X: Self.Input, y: Optional[Self.Target],
        names: Optional[List[String]] = None,
    ) raises:
        if self._params.strategy != "most_frequent" and self._params.strategy != "constant":
            raise Error("ValueError: StringSimpleImputer supports only most_frequent and constant; select strategy explicitly")
        var mask = X.missing_mask(self._params.missing_values)
        var layout = FeatureLayout()
        layout.fit(mask, keep_empty_features=self._params.keep_empty_features, error_on_new=False)
        comptime if not Self.mixed_output:
            if self._params.strategy == "most_frequent" and self._params.keep_empty_features and len(layout.empty_features) != 0:
                raise Error(
                    "ValueError: an empty most_frequent feature requires numeric"
                    " zero; use MixedStringSimpleImputer to retain it"
                )
        var statistics = List[Optional[Self.Values.Cell]](capacity=X.columns())
        for j in range(X.columns()):
            var counts = Dict[String, Int]()
            var observed = False
            for i in range(X.rows()):
                if not mask.unsafe_get(i * X.columns() + j):
                    observed = True
                    if self._params.strategy == "most_frequent":
                        var value = X.get(i, j).value().copy()
                        if value in counts:
                            counts[value] += 1
                        else:
                            counts[value] = 1
            var statistic: Optional[String] = None
            if observed or self._params.keep_empty_features:
                if self._params.strategy == "constant":
                    statistic = self._params.fill_value.value().copy() if self._params.fill_value else String("missing_value")
                else:
                    var best_count = 0
                    for entry in counts.items():
                        if entry.value > best_count or (entry.value == best_count and entry.key < statistic.value()):
                            statistic = entry.key.copy()
                            best_count = entry.value
            comptime if Self.mixed_output:
                if statistic:
                    statistics.append(Self.Values._text_cell(statistic.value().copy()))
                elif self._params.keep_empty_features:
                    statistics.append(
                        rebind[Self.Values.Cell](Variant[String, Int](0))
                    )
                else:
                    statistics.append(None)
            else:
                statistics.append(rebind[Optional[Self.Values.Cell]](statistic^))
        var indicator: Optional[MissingIndicator[DType.float64]] = None
        if self._params.add_indicator:
            var next_indicator = MissingIndicator[DType.float64](error_on_new=False)
            next_indicator.fit_mask(mask)
            indicator = next_indicator^
        var warnings = _dropped_feature_warnings(
            layout.retained_features, X.columns(), names, self._params.strategy,
        )
        self.statistics_ = statistics^
        self.indicator_ = indicator^
        self._layout = layout^
        self.n_features_in_ = X.columns()
        self.feature_names_in_ = names.copy()
        self.fit_warnings = warnings^

    def fit_named(mut self, X: Self.Input, feature_names: List[String], y: Optional[Self.Target] = None) raises:
        if len(feature_names) != X.columns():
            raise Error("ValueError: feature_names length mismatch")
        self._fit(X, y, Optional(feature_names.copy()))

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        self._layout.state.check_features(X.columns())
        var mask = X.missing_mask(self._params.missing_values)
        var cells = List[Optional[Self.Values.Cell]](
            capacity=X.rows() * len(self._layout.retained_features)
        )
        for i in range(X.rows()):
            for j in self._layout.retained_features:
                if mask.unsafe_get(i * X.columns() + j):
                    cells.append(self.statistics_[j].copy())
                else:
                    var observed = X.get(i, j)
                    comptime if Self.mixed_output:
                        cells.append(Self.Values._text_cell(observed.value().copy()))
                    else:
                        cells.append(rebind[Optional[Self.Values.Cell]](observed^))
        var values = Self.Values(cells, X.rows(), len(self._layout.retained_features))
        var indicators = nm.zeros[DType.bool](nm.Shape(X.rows(), 0))
        if self._params.add_indicator:
            indicators = self._layout.indicator(mask)
        return Self.Transformed(values^, indicators^)

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def transform[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.Transformed:
        var names = X.schema().names.copy()
        _check_string_table_features(self._layout, names, self.feature_names_in_)
        return self.transform(_string_table_input(X, len(names)))

    def fit_transform[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed:
        var matrix = self._fit_table_input(X, y)
        return self.transform(matrix)

    def transform_table[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.LabeledOutput:
        return self._label_output(self.transform(X))

    def fit_transform_table[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        return self._label_output(self.fit_transform(X, y))

    def transform_output[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.TransformOutput:
        return self._selected_output(self.transform(X))

    def fit_transform_output[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        return self._selected_output(self.fit_transform(X, y))

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        """Name retained features followed by Boolean indicator columns."""
        return self._label_output(self.transform(X))

    def _label_output(self, var result: Self.Transformed) raises -> Self.LabeledOutput:
        var names = self.get_feature_names_out()
        comptime if Self.mixed_output:
            var mixed = rebind_var[_StringResult[True]](result^)
            return rebind_var[Self.LabeledOutput](_LabeledMixedStringImputation(mixed^, names^))
        else:
            return rebind_var[Self.LabeledOutput](
                Self._string_table(rebind[StringImputationResult](result), names)
            )

    @staticmethod
    def _string_table(result: StringImputationResult, names: List[String]) raises -> ColumnTable[DType.float64]:
        var rows = result.values.rows()
        var width = result.values.columns()
        var table = ColumnTable[DType.float64](nm.zeros[DType.float64](nm.Shape(rows, 0)), [])
        for j in range(width):
            var column = List[String](capacity=rows)
            for i in range(rows):
                var value = result.values.get(i, j)
                if not value:
                    raise Error("ValueError: retained string imputation output contains a missing cell")
                column.append(value.value().copy())
            table.add_strings(names[j], column)
        _append_indicator_columns(table, result.indicators, names, start=width)
        return table^

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X)

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        """Select the container returned by the runtime transform methods."""
        if transform:
            var mode = transform.value()
            if mode != "default" and mode != "table":
                raise Error(t"ValueError: StringSimpleImputer output must be 'default' or 'table', got '{mode}'")
            self._table_output = mode == "table"
        return self

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        return self._selected_output(self.transform(X))

    def _selected_output(self, var result: Self.Transformed) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(self._label_output(result^))
        return Self.TransformOutput(result^)

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X)

    def inverse_transform(self, X: Self.Transformed) raises -> StringMatrix:
        self._layout.state.check_features(self.n_features_in_)
        if not self._params.add_indicator:
            raise Error("ValueError: inverse_transform requires add_indicator=True")
        raise Error("ValueError: inverse_transform is unsupported for strings; the reference inverse requires numeric values")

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
        for j in self._layout.retained_features:
            result.append(names[j])
        if self._params.add_indicator:
            for j in self._layout.indicator_features:
                result.append("missingindicator_" + names[j])
        return result^


comptime StringSimpleImputer = _StringSimpleImputer[False]
comptime MixedStringSimpleImputer = _StringSimpleImputer[True]


struct CategoricalStringImputer(Imputer, FeatureNamesOut, EstimatorClassName, Copyable, Movable):
    """Adapt the string imputer to the categorical encoder input contract."""

    comptime Column = CategoricalColumn[StringCategories]
    comptime Input = List[Self.Column]
    comptime Target = nm.NDArray[DType.float64]
    comptime Transformed = Self.Input
    comptime Params = StringSimpleParams

    var _imputer: StringSimpleImputer

    def __init__(out self, imputer: StringSimpleImputer) raises:
        self._imputer = imputer.__sklearn_clone__()

    @staticmethod
    def name() -> String:
        return "SimpleImputer"

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._imputer.get_params(deep)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _ = self._imputer.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self._imputer)

    def __sklearn_is_fitted__(self) -> Bool:
        return self._imputer.__sklearn_is_fitted__()

    def get_fit_warnings(self) -> List[FitWarning]:
        """Return an owned copy of the fitted string imputer's warnings."""
        return self._imputer.fit_warnings.copy()

    def _check_output(self) raises:
        if self._imputer._params.add_indicator:
            raise Error("ValueError: categorical imputer output cannot include Boolean indicators")

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self._check_output()
        _ = self._imputer.fit(_string_matrix(X))
        return self

    def fit[dtype: DType, origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[dtype],
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self._check_output()
        _ = self._imputer.fit(X)
        return self

    @staticmethod
    def _categorical_result(result: StringImputationResult) raises -> Self.Transformed:
        var columns = Self.Transformed(capacity=result.values.columns())
        for column in range(result.values.columns()):
            var cells = List[Optional[String]](capacity=result.values.rows())
            for row in range(result.values.rows()):
                cells.append(result.values.get(row, column))
            columns.append(categorical_column(cells))
        return columns^

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        self._imputer._layout.state.check_features(len(X))
        return Self._categorical_result(self._imputer.transform(_string_matrix(X)))

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        self._check_output()
        return Self._categorical_result(self._imputer.fit_transform(_string_matrix(X)))

    def transform[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.Transformed:
        return Self._categorical_result(self._imputer.transform(X))

    def fit_transform[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed:
        self._check_output()
        return Self._categorical_result(self._imputer.fit_transform(X))

    @staticmethod
    def _labeled_result[dtype: DType](
        columns: Self.Transformed, names: List[String], rows: Int,
    ) raises -> ColumnTable[dtype]:
        var table = ColumnTable[dtype](nm.zeros[dtype](nm.Shape(rows, 0)), [])
        for j in range(len(columns)):
            table.add_categorical(names[j], columns[j])
        return table^

    def transform_table[dtype: DType](self, X: ColumnTable[dtype]) raises -> ColumnTable[dtype]:
        var columns = self.transform(X)
        var names = self.get_feature_names_out(X.schema().names.copy())
        return Self._labeled_result[dtype](columns, names, X.rows())

    def fit_transform_table[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Optional[Self.Target] = None,
    ) raises -> ColumnTable[dtype]:
        var columns = self.fit_transform(X, y)
        return Self._labeled_result[dtype](columns, self.get_feature_names_out(), X.rows())

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        return self._imputer.get_feature_names_out(input_features)


struct StringIndicatorParams(Copyable, Movable):
    var missing_values: Optional[String]
    var features: String
    var sparse: Variant[Bool, String]
    var error_on_new: Bool

    def __init__(out self, *, missing_values: Optional[String] = None, features: String = "missing-only", sparse: Variant[Bool, String] = "auto", error_on_new: Bool = True):
        self.missing_values = missing_values.copy()
        self.features = features
        self.sparse = sparse.copy()
        self.error_on_new = error_on_new


struct StringMissingIndicator(
    UnsupervisedEstimator, TransformerMixin, FitTransformer, FeatureNamesOut,
    LabeledTransformer, ConfigurableTransformOutput, Copyable, Movable,
):
    comptime Params = StringIndicatorParams
    comptime Input = StringMatrix
    comptime Target = StringMatrix
    comptime Transformed = nm.NDArray[DType.bool]
    comptime LabeledOutput = ColumnTable[DType.float64]
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    var _params: Self.Params
    var _table_output: Bool
    var _layout: FeatureLayout
    var features_: List[Int]
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]

    def __init__(out self, *, missing_values: Optional[String] = None, features: String = "missing-only", sparse: Variant[Bool, String] = "auto", error_on_new: Bool = True):
        self._params = Self.Params(missing_values=missing_values, features=features, sparse=sparse, error_on_new=error_on_new)
        self._table_output = False
        self._layout = FeatureLayout()
        self.features_ = List[Int]()
        self.n_features_in_ = 0
        self.feature_names_in_ = None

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
        self = Self(missing_values=params.missing_values, features=params.features, sparse=params.sparse, error_on_new=params.error_on_new)
        self._table_output = table_output
        return self

    def _updated_params(self, features: Optional[String], sparse: Optional[Bool], error_on_new: Optional[Bool]) raises -> Self.Params:
        var params = self.get_params()
        if features:
            params.features = features.value().copy()
        if sparse:
            params.sparse = sparse.value()
        if error_on_new:
            params.error_on_new = error_on_new.value()
        return params^

    def set_params[origin: MutOrigin](ref[origin] self, *, features: Optional[String] = None, sparse: Optional[Bool] = None, error_on_new: Optional[Bool] = None) raises -> ref[self] Self:
        var params = self._updated_params(features, sparse, error_on_new)
        return self.set_params(params)

    def set_params[origin: MutOrigin](ref[origin] self, *, sparse: String, features: Optional[String] = None, error_on_new: Optional[Bool] = None) raises -> ref[self] Self:
        var params = self._updated_params(features, None, error_on_new)
        params.sparse = sparse
        return self.set_params(params)

    def set_params[origin: MutOrigin](ref[origin] self, *, missing_values: Optional[String], features: Optional[String] = None, sparse: Optional[Bool] = None, error_on_new: Optional[Bool] = None) raises -> ref[self] Self:
        var params = self._updated_params(features, sparse, error_on_new)
        params.missing_values = missing_values.copy()
        return self.set_params(params)

    def set_params[origin: MutOrigin](ref[origin] self, *, missing_values: Optional[String], sparse: String, features: Optional[String] = None, error_on_new: Optional[Bool] = None) raises -> ref[self] Self:
        var params = self._updated_params(features, None, error_on_new)
        params.sparse = sparse
        params.missing_values = missing_values.copy()
        return self.set_params(params)

    def __sklearn_clone__(self) raises -> Self:
        var result = Self(
            missing_values=self._params.missing_values, features=self._params.features,
            sparse=self._params.sparse, error_on_new=self._params.error_on_new,
        )
        result._table_output = self._table_output
        return result^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._layout.state.is_fitted()

    def fit_mask(mut self, mask: nm.NDArray[DType.bool]) raises:
        if self._params.sparse.isa[String]():
            if self._params.sparse[String] != "auto":
                raise Error("ValueError: sparse must be a Bool or 'auto'")
        elif self._params.sparse[Bool]:
            raise Error("ValueError: sparse output is deferred; select sparse=False or 'auto'")
        self._layout.fit(mask, features=self._params.features, error_on_new=self._params.error_on_new)
        self.features_ = self._layout.indicator_features.copy()
        self.n_features_in_ = mask.shape[1]
        self.feature_names_in_ = None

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

    def _fit(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises:
        var mask = X.missing_mask(self._params.missing_values)
        self.fit_mask(mask)

    def fit_named(mut self, X: Self.Input, feature_names: List[String], y: Optional[Self.Target] = None) raises:
        if len(feature_names) != X.columns():
            raise Error("ValueError: feature_names length mismatch")
        _ = self.fit(X, y)
        self.feature_names_in_ = feature_names.copy()

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        self._layout.state.check_features(X.columns())
        var mask = X.missing_mask(self._params.missing_values)
        return self._layout.indicator(mask)

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def fit[dtype: DType, origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[dtype],
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        _ = self._fit_table_mask(X)
        return self

    def _fit_table_mask[dtype: DType](
        mut self, X: ColumnTable[dtype],
    ) raises -> Self.Transformed:
        var names = X.schema().names.copy()
        var matrix = _string_table_input(X, len(names))
        var mask = matrix.missing_mask(self._params.missing_values)
        self.fit_mask(mask)
        self.feature_names_in_ = names^
        return mask^

    def transform[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.Transformed:
        var names = X.schema().names.copy()
        _check_string_table_features(self._layout, names, self.feature_names_in_)
        return self.transform(_string_table_input(X, len(names)))

    def fit_transform[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed:
        var mask = self._fit_table_mask(X)
        return self._layout.indicator(mask)

    def transform_table[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.LabeledOutput:
        return _indicator_table(self.transform(X), self.get_feature_names_out())

    def fit_transform_table[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        return _indicator_table(self.fit_transform(X, y), self.get_feature_names_out())

    def transform_output[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.TransformOutput:
        return self._selected_output(self.transform(X))

    def fit_transform_output[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        return self._selected_output(self.fit_transform(X, y))

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        """Select the container returned by the runtime transform methods."""
        if transform:
            var mode = transform.value()
            if mode != "default" and mode != "table":
                raise Error(t"ValueError: StringMissingIndicator output must be 'default' or 'table', got '{mode}'")
            self._table_output = mode == "table"
        return self

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        return self._selected_output(self.transform(X))

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        return self._selected_output(self.fit_transform(X, y))

    def _selected_output(self, var mask: Self.Transformed) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(_indicator_table(mask, self.get_feature_names_out()))
        return Self.TransformOutput(mask^)

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        """Return indicators with fitted or generated names."""
        return _indicator_table(self.transform(X), self.get_feature_names_out())

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        return _indicator_table(self.fit_transform(X, y), self.get_feature_names_out())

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
        for j in self.features_:
            result.append("missingindicator_" + names[j])
        return result^
