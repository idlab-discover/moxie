"""Dense missing indicators using the family-owned missingness layout."""
import numojo as nm
from std.utils import Variant
from moxie._categorical import (
    CategoricalColumn, CategoryDomain, NumericCategories, StringCategories,
)
from moxie.compose._table import ColumnSchema, ColumnTable
from moxie._feature_metadata import FeatureNamesOut
from moxie.base import (
    ConfigurableTransformOutput, FitTransformer, LabeledTransformer,
    TransformerMixin, UnsupervisedEstimator,
)
from moxie.impute._plumbing import MissingValue, missing_mask, FeatureLayout, validate_matrix


def _indicator_mask[dtype: DType](X: nm.NDArray[dtype], marker: MissingValue[dtype]) raises -> nm.NDArray[DType.bool]:
    comptime if dtype == DType.float32 or dtype == DType.float64:
        return missing_mask(X, marker)
    else:
        comptime assert dtype == DType.int8 or dtype == DType.int16 or dtype == DType.int32 or dtype == DType.int64 or dtype == DType.uint8 or dtype == DType.uint16 or dtype == DType.uint32 or dtype == DType.uint64
        validate_matrix(X)
        var mask = nm.zeros[DType.bool](nm.Shape(X.shape[0], X.shape[1]))
        # Integer data cannot contain NaN. Preserve exact integer sentinel equality.
        if not marker.is_nan:
            for i in range(X.shape[0]):
                for j in range(X.shape[1]):
                    mask.unsafe_set(i * X.shape[1] + j, X.unsafe_get(i * Int(X.strides[0]) + j * Int(X.strides[1])) == marker.value)
        return mask^


def _category_mask[dtype: DType](
    X: ColumnTable[dtype], index: Int,
) raises -> nm.NDArray[DType.bool]:
    if X.has_categorical_domain[StringCategories](index):
        return X._copy_category[StringCategories](index).missing_mask()
    comptime domains = (DType.bool, DType.int64, DType.float32, DType.float64)
    comptime for i in range(len(domains)):
        comptime Domain = NumericCategories[domains[i]]
        if X.has_categorical_domain[Domain](index):
            return X._copy_category[Domain](index).missing_mask()
    raise Error("TypeError: unsupported categorical indicator domain")


def _table_indicator_mask[dtype: DType](
    X: ColumnTable[dtype], schema: ColumnSchema, marker: MissingValue[dtype],
) raises -> nm.NDArray[DType.bool]:
    var width = len(schema.dtypes)
    if "category" not in schema.dtypes and "string" not in schema.dtypes:
        return _indicator_mask(X._numeric_input(), marker)
    var rows = X.rows()
    if rows == 0:
        raise Error("ValueError: input must have samples and features")
    if "category" in schema.dtypes and not marker.is_nan:
        raise Error("ValueError: categorical indicators require the column missing tag")

    var mask = nm.zeros[DType.bool](nm.Shape(rows, width))
    var numeric = List[Int](capacity=width)
    for j in range(width):
        if schema.dtypes[j] == "category":
            var missing = _category_mask(X, j)
            for row in range(rows):
                mask.unsafe_set(row * width + j, missing.unsafe_get(row))
        elif schema.dtypes[j] != "string":
            numeric.append(j)
    if len(numeric) > 0:
        var missing = _indicator_mask(X._select_numeric(numeric, False), marker)
        for row in range(rows):
            for j in range(len(numeric)):
                mask.unsafe_set(row * width + numeric[j], missing.unsafe_get(row * len(numeric) + j))
    return mask^


def _indicator_table(
    mask: nm.NDArray[DType.bool], names: List[String],
) raises -> ColumnTable[DType.float64]:
    """Attach names while preserving Boolean column storage."""
    var table = ColumnTable(nm.zeros[DType.float64](nm.Shape(mask.shape[0], 0)), [])
    _append_indicator_columns(table, mask, names)
    return table^


def _append_indicator_columns(
    mut table: ColumnTable[DType.float64], mask: nm.NDArray[DType.bool],
    names: List[String], start: Int = 0,
) raises:
    if len(names) - start != mask.shape[1]:
        raise Error("ValueError: indicator names must match the mask width")
    var rows = mask.shape[0]
    for j in range(mask.shape[1]):
        var column = mask.view_with_layout(
            nm.Shape(rows), nm.NDArrayStrides(mask.strides[0]),
            mask.offset + j * Int(mask.strides[1]),
        )
        table.add_numeric(names[start + j], column)


struct IndicatorParams[dtype: DType](Copyable, Movable):
    var missing_values: MissingValue[Self.dtype]
    var features: String
    var sparse: Variant[Bool, String]
    var error_on_new: Bool

    def __init__(out self, *, missing_values: MissingValue[Self.dtype] = MissingValue[Self.dtype](), features: String = "missing-only", sparse: Variant[Bool, String] = "auto", error_on_new: Bool = True):
        self.missing_values = missing_values.copy()
        self.features = features
        self.sparse = sparse.copy()
        self.error_on_new = error_on_new


struct MissingIndicator[dtype: DType = DType.float64](
    UnsupervisedEstimator, TransformerMixin, FitTransformer, FeatureNamesOut,
    LabeledTransformer, ConfigurableTransformOutput, Copyable, Movable,
):
    comptime Params = IndicatorParams[Self.dtype]
    comptime Input = nm.NDArray[Self.dtype]
    comptime _DenseTable = ColumnTable[Self.dtype]
    comptime Target = nm.NDArray[Self.dtype]
    comptime Transformed = nm.NDArray[DType.bool]
    comptime LabeledOutput = ColumnTable[DType.float64]
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    comptime _floating = Self.dtype == DType.float32 or Self.dtype == DType.float64
    var _params: Self.Params
    var _table_output: Bool
    var _layout: FeatureLayout
    var features_: List[Int]
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]

    def __init__(out self, *, missing_values: MissingValue[Self.dtype] = MissingValue[Self.dtype](), features: String = "missing-only", sparse: Variant[Bool, String] = "auto", error_on_new: Bool = True):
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

    def set_params[origin: MutOrigin](ref[origin] self, *, missing_values: Optional[MissingValue[Self.dtype]] = None, features: Optional[String] = None, sparse: Optional[Bool] = None, error_on_new: Optional[Bool] = None) raises -> ref[self] Self:
        var params = self.get_params()
        if missing_values:
            params.missing_values = missing_values.value().copy()
        if features:
            params.features = features.value()
        if sparse:
            params.sparse = sparse.value()
        if error_on_new:
            params.error_on_new = error_on_new.value()
        return self.set_params(params)

    def set_params[origin: MutOrigin](ref[origin] self, *, sparse: String, missing_values: Optional[MissingValue[Self.dtype]] = None, features: Optional[String] = None, error_on_new: Optional[Bool] = None) raises -> ref[self] Self:
        var params = self.get_params()
        if missing_values:
            params.missing_values = missing_values.value().copy()
        params.sparse = sparse
        if features:
            params.features = features.value()
        if error_on_new:
            params.error_on_new = error_on_new.value()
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
        var mask = _indicator_mask(X, self._params.missing_values)
        self.fit_mask(mask)

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self._DenseTable,
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self where Self._floating:
        """Fit from named numeric, text, or categorical columns."""
        _ = self._fit_table_mask(X)
        return self

    def _fit_table_mask(
        mut self, X: Self._DenseTable,
    ) raises -> Self.Transformed where Self._floating:
        var schema = X.schema()
        var mask = _table_indicator_mask(X, schema, self._params.missing_values)
        self.fit_mask(mask)
        self.feature_names_in_ = schema.names.copy()
        return mask^

    def fit_named(mut self, X: Self.Input, feature_names: List[String], y: Optional[Self.Target] = None) raises:
        if X.ndim != 2 or len(feature_names) != X.shape[1]:
            raise Error("ValueError: feature_names length mismatch")
        _ = self.fit(X, y)
        self.feature_names_in_ = feature_names.copy()

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        self._layout.state.check_features(X.shape[1] if X.ndim == 2 else 0)
        var mask = _indicator_mask(X, self._params.missing_values)
        return self._layout.indicator(mask)

    def transform(
        self, X: Self._DenseTable,
    ) raises -> Self.Transformed where Self._floating:
        var schema = X.schema()
        self._layout.state.check_features(len(schema.names))
        if self.feature_names_in_ and schema.names != self.feature_names_in_.value():
            raise Error("ValueError: input_features differ from fitted names")
        return self._layout.indicator(
            _table_indicator_mask(X, schema, self._params.missing_values),
        )

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def fit_transform(
        mut self, X: Self._DenseTable, y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed where Self._floating:
        var mask = self._fit_table_mask(X)
        return self._layout.indicator(mask)

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        """Select the container returned by the runtime transform methods."""
        if transform:
            var mode = transform.value()
            if mode != "default" and mode != "table":
                raise Error(t"ValueError: MissingIndicator output must be 'default' or 'table', got '{mode}'")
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

    def transform_table(
        self, X: Self._DenseTable,
    ) raises -> Self.LabeledOutput where Self._floating:
        return _indicator_table(self.transform(X), self.get_feature_names_out())

    def transform_output(
        self, X: Self._DenseTable,
    ) raises -> Self.TransformOutput where Self._floating:
        return self._selected_output(self.transform(X))

    def fit_transform_output(
        mut self, X: Self._DenseTable, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput where Self._floating:
        return self._selected_output(self.fit_transform(X, y))

    def fit_transform_table(
        mut self, X: Self._DenseTable, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput where Self._floating:
        return _indicator_table(self.fit_transform(X, y), self.get_feature_names_out())

    def _categorical_mask[Domain: CategoryDomain](
        self, X: List[CategoricalColumn[Domain]],
    ) raises -> Self.Transformed:
        if not self._params.missing_values.is_nan:
            raise Error("ValueError: categorical indicators require the column missing tag")
        if len(X) == 0 or X[0].rows() == 0:
            raise Error("ValueError: input must have samples and features")
        var rows = X[0].rows()
        var width = len(X)
        var mask = nm.zeros[DType.bool](nm.Shape(rows, width))
        for j in range(width):
            if X[j].rows() != rows:
                raise Error("ValueError: categorical columns must have matching rows")
            var column_mask = X[j].missing_mask()
            for i in range(rows):
                mask.unsafe_set(i * width + j, column_mask.unsafe_get(i))
        return mask^

    def fit[Domain: CategoryDomain](
        mut self, X: List[CategoricalColumn[Domain]],
    ) raises -> ref[self] Self:
        self.fit_mask(self._categorical_mask(X))
        return self

    def fit_named[Domain: CategoryDomain](
        mut self, X: List[CategoricalColumn[Domain]], feature_names: List[String],
    ) raises:
        if len(feature_names) != len(X):
            raise Error("ValueError: feature_names length mismatch")
        _ = self.fit(X)
        self.feature_names_in_ = feature_names.copy()

    def transform[Domain: CategoryDomain](
        self, X: List[CategoricalColumn[Domain]],
    ) raises -> Self.Transformed:
        self._layout.state.check_features(len(X))
        return self._layout.indicator(self._categorical_mask(X))

    def fit_transform[Domain: CategoryDomain](
        mut self, X: List[CategoricalColumn[Domain]],
    ) raises -> Self.Transformed:
        var mask = self._categorical_mask(X)
        self.fit_mask(mask)
        return self._layout.indicator(mask)

    def transform_output[Domain: CategoryDomain](
        self, X: List[CategoricalColumn[Domain]],
    ) raises -> Self.TransformOutput:
        return self._selected_output(self.transform(X))

    def fit_transform_output[Domain: CategoryDomain](
        mut self, X: List[CategoricalColumn[Domain]],
    ) raises -> Self.TransformOutput:
        return self._selected_output(self.fit_transform(X))

    def transform_table[Domain: CategoryDomain](
        self, X: List[CategoricalColumn[Domain]],
    ) raises -> Self.LabeledOutput:
        return _indicator_table(self.transform(X), self.get_feature_names_out())

    def fit_transform_table[Domain: CategoryDomain](
        mut self, X: List[CategoricalColumn[Domain]],
    ) raises -> Self.LabeledOutput:
        return _indicator_table(self.fit_transform(X), self.get_feature_names_out())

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
