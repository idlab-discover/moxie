# scikit-learn developers, BSD-3-Clause.
# See families/ensemble/LICENSES/scikit-learn.txt.
"""Fit utilities for dense histogram boosting estimators."""

from std.builtin.sort import sort
from std.collections import Set
from std.math import isfinite, isnan, nan
from std.utils import Variant

from numojo import NDArray, Shape

from moxie._categorical import CategoricalColumn, CategoryDomain, NumericCategories, StringCategories
from moxie.utils._random import check_random_state
from moxie.compose._table import ColumnSchema, ColumnTable

from .binning import _Categories

from .feature_sampling import _FeatureSampler


comptime _Values = NDArray[DType.float64]
comptime _EarlyStopping = Variant[Bool, String]
comptime _ValidationSize = Variant[Int, Float64]
comptime _Interactions = Variant[String, List[List[Int]]]
comptime HistGradientBoostingCategoricalFeatures = Variant[
    NoneType, type_of(None), String, List[Bool], List[Int], List[String]
]


def _categorical_mask(
    selection: HistGradientBoostingCategoricalFeatures, n_features: Int,
    schema: Optional[ColumnSchema] = None,
) raises -> List[Bool]:
    if selection.isa[List[Bool]]():
        ref mask = selection[List[Bool]]
        if mask:
            if len(mask) != n_features:
                raise Error("ValueError: categorical mask must match feature count")
            return mask.copy()

    var mask = List[Bool](length=n_features, fill=False)
    if selection.isa[List[Int]]():
        for feature in selection[List[Int]]:
            if not (0 <= feature < n_features):
                raise Error("ValueError: categorical feature index out of range")
            mask[feature] = True
    elif selection.isa[List[String]]():
        for name in selection[List[String]]:
            if not schema:
                raise Error("ValueError: categorical feature names require named training data")
            mask[schema.value().index(name)] = True
    elif selection.isa[String]():
        if selection[String] != "from_dtype":
            raise Error("ValueError: categorical_features string must be from_dtype")
        if schema:
            for feature in range(n_features):
                mask[feature] = schema.value().dtypes[feature] == "category"
    return mask^


@fieldwise_init
struct _NumericInputDomain(Copyable, Movable):
    var values: NumericCategories[DType.float64]


comptime _FittedDomain = Variant[
    _NumericInputDomain, StringCategories, NumericCategories[DType.bool], NumericCategories[DType.int64],
    NumericCategories[DType.float32], NumericCategories[DType.float64],
]
comptime _stored_dtypes = (DType.bool, DType.int64, DType.float32, DType.float64)


def _observed_codes[Domain: CategoryDomain](
    column: CategoricalColumn[Domain], max_bins: Int,
) raises -> List[Int]:
    var seen = Set[Int]()
    var codes = column.codes()
    for row in range(codes.size):
        var code = Int(codes.unsafe_get(row))
        if code >= 0:
            seen.add(code)
            if len(seen) > max_bins:
                raise Error("ValueError: categorical cardinality exceeds max_bins")
    var result = List[Int](capacity=len(seen))
    for code in seen:
        result.append(code)
    sort(Span(result))
    return result^


def _fit_stored[dtype: DType](
    X: ColumnTable[dtype], feature: Int, kind: String, max_bins: Int,
) raises -> _FittedDomain:
    var indices: List[Int] = [feature]
    if kind == "string" or X.has_categorical_domain[StringCategories](feature):
        var columns = X._string_categories(indices)
        var domain = columns[0].domain()
        var values = List[String]()
        for code in _observed_codes(columns[0], max_bins):
            values.append(domain.get(code))
        sort(Span(values))
        return _FittedDomain(StringCategories(values))
    comptime for i in range(len(_stored_dtypes)):
        comptime category_dtype = _stored_dtypes[i]
        comptime Domain = NumericCategories[category_dtype]
        if X.has_categorical_domain[Domain](feature):
            var columns = X.categorical_columns[Domain](indices)
            var domain = columns[0].domain()
            var observed = _observed_codes(columns[0], max_bins)
            var values = NDArray[category_dtype](Shape(len(observed)))
            for j in range(len(observed)):
                values.unsafe_set(j, domain.get(observed[j]))
            return _FittedDomain(Domain(values))
    raise Error("TypeError: unsupported categorical domain")


def _write_stored[Domain: CategoryDomain, dtype: DType](
    column: CategoricalColumn[Domain], fitted: Domain,
    mut output: NDArray[dtype], offset: Int,
) raises:
    var domain = column.domain()
    var mapping = List[Int](capacity=domain.size())
    for code in range(domain.size()):
        mapping.append(fitted.find(domain.get(code)))
    var codes = column.codes()
    for row in range(codes.size):
        var code = Int(codes.unsafe_get(row))
        var mapped = mapping[code] if code >= 0 else -1
        output.unsafe_set(offset + row, Scalar[dtype](mapped) if mapped >= 0 else nan[dtype]())


def _same_domain[Domain: CategoryDomain](current: Domain, fitted: Domain) raises -> Bool:
    if current.size() != fitted.size():
        return False
    for i in range(current.size()):
        if current.get(i) != fitted.get(i):
            return False
    return True


struct _CategoryEncoder(Copyable, Movable):
    """Maps input columns to the reference's categorical-first layout."""

    var _columns: List[Int]
    var _domains: List[_FittedDomain]
    var _requires_table: Bool

    def __init__[dtype: DType](
        out self, X: NDArray[dtype], mask: List[Bool], max_bins: Int
    ) raises:
        self._columns = Self._ordered_columns(mask)
        self._domains = List[_FittedDomain]()
        self._requires_table = False
        for feature in range(len(mask)):
            if mask[feature]:
                self._domains.append(_NumericInputDomain(Self._fit_column(X, feature, max_bins)))

    def __init__[dtype: DType](
        out self, X: ColumnTable[dtype], schema: ColumnSchema, mask: List[Bool], max_bins: Int,
    ) raises:
        self._columns = Self._ordered_columns(mask)
        self._domains = List[_FittedDomain]()
        self._requires_table = False
        for feature in range(len(mask)):
            if not mask[feature]:
                continue
            var kind = schema.dtypes[feature]
            if kind == "category" or kind == "string":
                self._domains.append(_fit_stored(X, feature, kind, max_bins))
                self._requires_table = True
            else:
                var values = X._select_numeric([feature], False)
                self._domains.append(_NumericInputDomain(Self._fit_column(values, 0, max_bins)))

    @staticmethod
    def _ordered_columns(mask: List[Bool]) -> List[Int]:
        var columns = List[Int]()
        for feature in range(len(mask)):
            if mask[feature]:
                columns.append(feature)
        if columns:
            for feature in range(len(mask)):
                if not mask[feature]:
                    columns.append(feature)
        return columns^

    @staticmethod
    def _fit_column[dtype: DType](
        X: NDArray[dtype], feature: Int, max_bins: Int
    ) raises -> NumericCategories[DType.float64]:
        var seen = Dict[Float64, Bool]()
        var values = List[Float64]()
        var offset = feature * X.strides[1]
        for row in range(X.shape[0]):
            var value = Float64(X.unsafe_get(row * X.strides[0] + offset))
            if isnan(value):
                continue
            if not isfinite(value):
                raise Error("ValueError: categorical features must be finite or NaN")
            # Normalize signed zero before hashing.
            if value == 0:
                value = 0
            if value not in seen:
                if len(values) == max_bins:
                    raise Error("ValueError: categorical cardinality exceeds max_bins")
                seen[value] = True
                values.append(value)
        sort(Span(values))
        var ordered = _Values(Shape(len(values)))
        for i in range(len(values)):
            ordered.unsafe_set(i, values[i])
        return NumericCategories[DType.float64](ordered)

    def transform[dtype: DType](self, X: NDArray[dtype]) raises -> NDArray[dtype]:
        if self._requires_table:
            raise Error("TypeError: fitted categorical columns require a ColumnTable")
        if not self._domains:
            return X.view_with_layout(X.shape, X.strides, X.offset)
        var encoded = NDArray[dtype](Shape(X.shape[0], X.shape[1]), order="F")
        for col in range(len(self._columns)):
            var input_offset = self._columns[col] * X.strides[1]
            var output_offset = col * encoded.strides[1]
            for row in range(X.shape[0]):
                var value = X.unsafe_get(row * X.strides[0] + input_offset)
                if col < len(self._domains):
                    value = self._encode_numeric(col, value)
                encoded.unsafe_set(output_offset + row, value)
        return encoded^

    def transform[dtype: DType](
        self, X: ColumnTable[dtype], names: Optional[List[String]],
    ) raises -> NDArray[dtype]:
        var schema = X.schema()
        if not self._domains:
            if names and names.value() != schema.names:
                raise Error("ValueError: feature names must match the names and order used during fit")
            return X._numeric_input()
        var indices = self._columns.copy()
        if names and names.value() != schema.names:
            for col in range(len(indices)):
                indices[col] = schema.index(names.value()[self._columns[col]])
        elif len(schema.names) != len(indices):
            raise Error("ValueError: feature count must match training")

        var rows = X.rows()
        var output = NDArray[dtype](Shape(rows, len(indices)), order="F")
        for col in range(len(self._domains)):
            var index = indices[col]
            var offset = col * rows
            ref domain = self._domains[col]
            if domain.isa[_NumericInputDomain]():
                var values = X._select_numeric([index], True)
                for row in range(rows):
                    output.unsafe_set(offset + row, self._encode_numeric(col, values.unsafe_get(row)))
            elif domain.isa[StringCategories]():
                var columns = X._string_categories([index])
                _write_stored(columns[0], domain[StringCategories], output, offset)
            else:
                comptime for i in range(len(_stored_dtypes)):
                    comptime Domain = NumericCategories[_stored_dtypes[i]]
                    if domain.isa[Domain]():
                        var columns = X._numeric_categories[_stored_dtypes[i]]([index])
                        _write_stored(columns[0], domain[Domain], output, offset)
        if len(indices) > len(self._domains):
            var numeric_indices = List[Int](capacity=len(indices) - len(self._domains))
            for col in range(len(self._domains), len(indices)):
                numeric_indices.append(indices[col])
            var numeric = X._select_numeric(numeric_indices, False)
            for col in range(numeric.shape[1]):
                var offset = (col + len(self._domains)) * rows
                for row in range(rows):
                    output.unsafe_set(offset + row, numeric.unsafe_get(row * numeric.strides[0] + col))
        return output^

    def _encode_numeric[dtype: DType](self, col: Int, value: Scalar[dtype]) raises -> Scalar[dtype]:
        if not isfinite(value) and not isnan(value):
            raise Error("ValueError: categorical features must be finite or NaN")
        var index = self._domains[col][_NumericInputDomain].values.find(Float64(value))
        return Scalar[dtype](index) if index >= 0 else nan[dtype]()

    def _domain_size(self, col: Int) -> Int:
        ref domain = self._domains[col]
        if domain.isa[StringCategories]():
            return domain[StringCategories].size()
        comptime for i in range(len(_stored_dtypes)):
            comptime Domain = NumericCategories[_stored_dtypes[i]]
            if domain.isa[Domain]():
                return domain[Domain].size()
        return domain[_NumericInputDomain].values.size()

    def categorical_mask(self) -> Optional[List[Bool]]:
        if not self._domains:
            return None
        var mask = List[Bool](length=len(self._columns), fill=False)
        for col in range(len(self._domains)):
            mask[self._columns[col]] = True
        return mask^

    def known_categories(self) -> Optional[_Categories]:
        if not self._domains:
            return None
        var categories = _Categories(length=len(self._columns), fill=None)
        for col in range(len(self._domains)):
            var size = self._domain_size(col)
            var codes = List[Float64](capacity=size)
            for code in range(size):
                codes.append(Float64(code))
            categories[col] = codes^
        return categories^

    def monotonic_constraints(
        self, constraints: Optional[List[Int]], n_features: Int
    ) raises -> List[Int]:
        if not constraints:
            return List[Int](length=n_features, fill=0)
        ref signs = constraints.value()
        if len(signs) != n_features:
            raise Error("ValueError: monotonic constraints must match feature count")
        if not self._domains:
            return signs.copy()
        var remapped = List[Int](capacity=n_features)
        for column in self._columns:
            remapped.append(signs[column])
        return remapped^

    def check_warm_start(self, prior: Self) raises:
        if self._columns != prior._columns or len(self._domains) != len(prior._domains):
            raise Error("ValueError: warm start requires the fitted categorical columns")
        for col in range(len(self._domains)):
            if not self._same_fitted_domain(prior, col):
                raise Error("ValueError: warm start requires the fitted category domains")

    def _same_fitted_domain(self, prior: Self, col: Int) raises -> Bool:
        ref current = self._domains[col]
        ref fitted = prior._domains[col]
        if current.isa[_NumericInputDomain]():
            return fitted.isa[_NumericInputDomain]() and _same_domain(
                current[_NumericInputDomain].values, fitted[_NumericInputDomain].values,
            )
        if current.isa[StringCategories]():
            return fitted.isa[StringCategories]() and _same_domain(
                current[StringCategories], fitted[StringCategories],
            )
        comptime for i in range(len(_stored_dtypes)):
            comptime Domain = NumericCategories[_stored_dtypes[i]]
            if current.isa[Domain]():
                return fitted.isa[Domain]() and _same_domain(current[Domain], fitted[Domain])
        return False



def _uses_early_stopping(
    early_stopping: _EarlyStopping, n_samples: Int
) raises -> Bool:
    if early_stopping.isa[Bool]():
        return early_stopping[Bool]
    if early_stopping[String] != "auto":
        raise Error("ValueError: early_stopping must be true, false, or auto")
    return n_samples > 10_000


def _check_settings(
    max_iter: Int,
    max_depth: Optional[Int],
    max_leaf_nodes: Optional[Int],
    learning_rate: Float64,
    max_features: Float64,
    max_bins: Int,
    n_iter_no_change: Int,
    tol: Float64,
    verbose: Int,
    validation_fraction: Optional[_ValidationSize],
) raises:
    if (
        max_iter < 1
        or max_depth.or_else(1) < 1
        or max_leaf_nodes.or_else(2) < 2
    ):
        raise Error("ValueError: invalid iteration, depth, or leaf limit")
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise Error("ValueError: learning_rate must be positive and finite")
    if not (0.0 < max_features <= 1.0) or not (2 <= max_bins <= 255):
        raise Error(
            "ValueError: max_features must be in (0, 1] and max_bins in [2,"
            " 255]"
        )
    if n_iter_no_change < 1 or not isfinite(tol) or tol < 0 or verbose < 0:
        raise Error(
            "ValueError: invalid early stopping tolerance, patience, or"
            " verbosity"
        )
    if validation_fraction:
        ref size = validation_fraction.value()
        if size.isa[Int]():
            if size[Int] < 1:
                raise Error("ValueError: validation row count must be positive")
        elif not (0.0 < size[Float64] < 1.0):
            raise Error("ValueError: validation fraction must be in (0, 1)")


def _interaction_groups(
    interaction_cst: Optional[_Interactions], n_features: Int
) raises -> List[List[Int]]:
    var groups = List[List[Int]]()
    if not interaction_cst:
        return groups^
    ref constraints = interaction_cst.value()
    if constraints.isa[String]():
        if constraints[String] == "no_interactions":
            for i in range(n_features):
                groups.append([i])
        elif constraints[String] == "pairwise":
            for i in range(n_features):
                for j in range(i + 1, n_features):
                    groups.append([i, j])
        else:
            raise Error("ValueError: unknown interaction constraint")
        return groups^
    groups = constraints[List[List[Int]]].copy()
    var listed = List[Bool](length=n_features, fill=False)
    for group in groups:
        for feature in group:
            if not (0 <= feature < n_features):
                raise Error(
                    "ValueError: interaction feature index is out of range"
                )
            listed[feature] = True
    var remaining = List[Int]()
    for i in range(n_features):
        if not listed[i]:
            remaining.append(i)
    if remaining:
        groups.append(remaining^)
    return groups^


def _take_rows[
    dtype: DType
](
    data: NDArray[dtype], indices: NDArray[DType.int64], start: Int, stop: Int
) raises -> NDArray[dtype]:
    var count = stop - start
    if data.ndim == 1:
        var vector = NDArray[dtype](Shape(count))
        for i in range(count):
            var row = Int(indices.unsafe_get(start + i))
            vector.unsafe_set(i, data.unsafe_get(row * data.strides[0]))
        return vector^

    var columns = data.shape[1]
    var matrix = NDArray[dtype](Shape(count, columns))
    for i in range(count):
        var row = Int(indices.unsafe_get(start + i))
        for j in range(columns):
            matrix.unsafe_set(
                i * columns + j,
                data.unsafe_get(row * data.strides[0] + j * data.strides[1]),
            )
    return matrix^


def _should_stop(scores: List[Float64], patience: Int, tol: Float64) -> Bool:
    if len(scores) <= patience:
        return False
    var start = len(scores) - patience
    var threshold = scores[start - 1] + tol
    for i in range(start, len(scores)):
        if scores[i] > threshold:
            return False
    return True


def _history(scores: List[Float64]) raises -> _Values:
    var result = _Values(Shape(len(scores)))
    for i in range(len(scores)):
        result.unsafe_set(i, scores[i])
    return result^


@fieldwise_init
struct _FitRandomState(Copyable, Movable):
    var split_seed: Int
    var feature_sampler: _FeatureSampler

    @staticmethod
    def start(random_state: Optional[Int]) raises -> Self:
        with check_random_state(random_state) as rng:
            var split_seed = rng[].randint(4294967295)
            var feature_seed = UInt32(rng[].randint(4294967295))
            return Self(split_seed, _FeatureSampler(feature_seed))


def _resume_history(scores: _Values) raises -> List[Float64]:
    if scores.ndim != 1:
        raise Error("ValueError: warm start requires rank-one score histories")
    var stride = scores.strides[0]
    var result = List[Float64](capacity=scores.size)
    for i in range(scores.size):
        result.append(scores.unsafe_get(i * stride))
    return result^


def _check_warm_start(
    max_iter: Int, n_iter: Int, n_features: Int, fitted_features: Int
) raises:
    if max_iter < n_iter:
        raise Error(
            t"ValueError: max_iter={max_iter} must be at least the fitted"
            t" n_iter_={n_iter} when warm_start is true"
        )
    if n_features != fitted_features:
        raise Error("ValueError: warm start requires the fitted feature count")
