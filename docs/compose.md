# Column and target composition (`moxie.compose`, mirrors `sklearn.compose`)

All four public names of `sklearn.compose` are implemented in pure Mojo:
`ColumnTransformer`, `make_column_transformer`, `make_column_selector` and
`TransformedTargetRegressor`. Input is a dense NuMojo rank-2
`NDArray[DType.float32]` / `NDArray[DType.float64]` or a native named
`ColumnTable[dtype]` (numeric, raw string and typed categorical columns);
ColumnTransformer output is a dense array of the same float dtype. The
module also owns `ColumnTable`/`ColumnSchema`, Moxie's native stand-in for a
DataFrame.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `ColumnTransformer` | partial | Typed entry list (up to 8 constructor arguments, more via `ColumnCons`); dense output only; `n_jobs` uses MAX CPU workers. |
| `make_column_transformer` | implemented | Up to 8 unnamed entries; sklearn auto-naming with `-1`, `-2` suffixes. |
| `make_column_selector` | partial | `dtype_include`/`dtype_exclude` on `ColumnTable`/`ColumnSchema`; `pattern` (regex) raises. |
| `TransformedTargetRegressor` | implemented | Static regressor/transformer types (default `LinearRegression` and function transformer); rank-1 and rank-2 targets. |

Native additions: `ColumnTable`, `ColumnSchema`, `ColumnEntry`, `ColumnKey`,
`Columns`, `ColumnCons`/`EndColumns`/`ColumnList`, `TableColumnTransformer`
(from `as_table_transformer()`), `TransformerRecord`, `TransformerSpec`,
`NoTransformer`, `ColumnTransformerParams`, `FeatureNamesOutOption`,
`FeatureNameFormatter`, `TargetFunction`, `TargetFunctionTransformer`
(+`Params`), `TransformedTargetRegressorParams`, and extension traits
(`ColumnComponent`, `ColumnComposer`, `FeatureNamesOut`,
`TransformedTargetRegressorAPI`, plus `BlockLayout`, `OutputSpan`,
`ColumnSelection`, `ColumnResolver`, `DenseBlockAssembler`, `FeatureNamer`,
`NestedComposition`).

## Usage

Mixed numeric and categorical columns from a named table:

```mojo
from moxie.utils._categorical import categorical_column
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer, make_column_selector
from moxie.impute import SimpleImputer
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OneHotEncoder, StandardScaler

var table = ColumnTable(X, names)            # X: (n, k) Float64, names: List[String]
table.add_numeric("rating", ratings)         # rank-1 Float32/Float64/Int64/Bool array
var cells: List[Optional[String]] = ["red", "blue", "red"]
table.add_categorical("color", categorical_column(cells))

var numeric: List[String] = ["number"]
var categorical: List[String] = ["category"]
var model = ColumnTransformer(
    ColumnEntry("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                make_column_selector(dtype_include=numeric^)),
    ColumnEntry("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
                make_column_selector(dtype_include=categorical^)),
)
var result = model.fit_transform(table)
var feature_names = model.get_feature_names_out()
```

Use the table transformer as a pipeline prefix:

```mojo
from moxie.linear_model import Ridge

var pipe = make_pipeline(model^.as_table_transformer(), Ridge())
_ = pipe.fit(table, y)
var predictions = pipe.predict(test_table)
```

Target transformation with typed functions:

```mojo
from moxie.compose import TransformedTargetRegressor

def log_y(y: NDArray[DType.float64]) raises -> NDArray[DType.float64]: ...
def exp_y(y: NDArray[DType.float64]) raises -> NDArray[DType.float64]: ...

var reg = TransformedTargetRegressor(func=log_y, inverse_func=exp_y)  # LinearRegression
_ = reg.fit(X, y)
var y_hat = reg.predict(X_new)
```

## Differences from scikit-learn

- The `transformers` list is a static type built from `ColumnEntry(name,
  component, columns)` arguments. A component must be a copyable
  `TransformerMixin` with `NDArray[dtype]` target and output; all components
  share one target type and output dtype. Mode-only entries
  (`"drop"`/`"passthrough"`) have type `NoTransformer`; declare
  `ColumnEntry[T](name, "drop", cols)` to swap in an estimator later. In
  dtype-generic code use `ColumnEntry[Component, dtype](...)`.
- Column keys: `Int` (rank-1 selection), position lists (negatives and repeats
  allowed), `Slice`, Boolean masks, a name, a name list,
  `ColumnKey.name_slice(start, stop)` (inclusive), a `make_column_selector`,
  or a callable `def(NDArray[dtype]) raises -> ColumnKey` evaluated at fit
  (numeric-only input). Named keys and selectors need a `ColumnTable`; on
  arrays they raise as in sklearn.
- Components receive `NDArray[dtype]` for numeric selections,
  `List[CategoricalColumn[Domain]]` for categorical selections of one domain,
  or `List[String]` for a scalar raw-text selection (e.g. CountVectorizer).
  Raw numeric columns are cast to the table dtype, so wide Int64 values and
  Float64 values in a Float32 table can round.
- `make_column_selector` takes lists of native dtype names: `"number"`,
  `"floating"`, `"float32"`, `"float64"`, `"integer"`/`"int"`/`"int64"`,
  `"bool"`, `"category"`, `"string"`. Pandas dtype objects are not accepted.
- `transformers_()` and `named_transformers_[T](name)` are methods
  (typed lookup returns a copy). A fitted passthrough is reported as a mode,
  not as an identity `FunctionTransformer`. `output_indices_` is `None` when
  nothing produced output.
- Parameters: `get_params()` returns `ColumnTransformerParams`;
  `set_transformer[T](name, value)` replaces an entry,
  `set_transformer_params[T](name, params)` updates nested parameters, and
  `remainder_params=` stands for `remainder__<param>`.
- `verbose_feature_names_out` accepts `True`, `False`, a
  `{transformer_name}`/`{feature_name}` template (no format specs or
  conversions), or a `def(String, String) raises -> String` formatter.
  Components must implement a `FeatureNamesOut` trait to contribute names.
- Named inference maps fitted columns by name, tolerates extra and dropped
  columns, and raises only for missing required columns. A failed fit leaves
  the previous fitted state intact (sklearn may partially overwrite it).
- `set_output(transform="table"|"default")` selects the result of
  `transform_output`/`fit_transform_output` (typed variant);
  `transform_table`/`fit_transform_table` always return a `ColumnTable`.
  Plain `transform`/`fit_transform` always return arrays.
- Metadata routing is typed and per call: `metadata=Dict[String, NDArray]` for
  sample weights, `copy_metadata=Dict[String, Bool]` for training copy
  requests, `metadata=Dict[String, Bool]` on `transform*` for inference copy
  requests, and `groups_metadata={"groups": SplitLabels(groups)}`
  (`SplitLabels` from `moxie.model_selection`) for row
  groups on named-table training (e.g. `TargetEncoder(cv=GroupKFold(3))`).
  Keys are validated before any component trains. Enclosing pipelines accept
  the same aliases.
- `n_jobs` runs components on MAX CPU workers with declaration-order output;
  negative values are relative to logical CPU count (no joblib backends).
  Custom components must be safe to run concurrently.
- TransformedTargetRegressor: regressor and transformer are type parameters
  (`TransformedTargetRegressor[dtype, R, T]`). `regressor=None` requires the
  default `LinearRegression[dtype]`; `transformer=None` requires the default
  `TargetFunctionTransformer[dtype]`; other combinations raise at fit.
  `func`/`inverse_func` are `TargetFunction[dtype]` values and must be given
  together. Nested parameters use `regressor_params=`/`transformer_params=`.
  Warnings print to stderr and are kept in `warnings_`. `score` accumulates R²
  in Float64 and takes only rank-one weight arrays. Matrix regressors also
  accept a `ColumnTable` (names checked at prediction); a regressor typed on
  `ColumnTable[dtype]` receives the table unchanged.
- Errors are Mojo `Error`s whose text starts with the sklearn exception type.

## Known gaps and numerical limits

- No sparse input, sparse component output or `sparse_threshold` density
  decision (the threshold is validated; `sparse_output_` is always `False`).
  Use dense components such as `OneHotEncoder(sparse_output=False)`.
- Regex `pattern` in `make_column_selector` raises.
- No pandas/Polars input or output, no sklearn `MetadataRouter` graph, no
  arbitrary metadata, no estimator tags or HTML display.
- A branch receiving row groups cannot also receive weights or copy flags.
- No general table callable selector; array callables need a numeric-only table.
- TransformedTargetRegressor: no arbitrary fit/predict metadata (only typed
  fit sample-weight routing); no sparse `X`. The function transformer has no
  `kw_args`, `feature_names_out`, `accept_sparse` or `set_output`.
- Each additional ColumnTransformer entry arity creates a new type
  specialization; large compositions increase compile time.

## Internal structure

All code is in `src/moxie/compose/`: `_column_transformer.mojo`
(ColumnTransformer, factories, routing), `_column_keys.mojo` (keys and
`make_column_selector`), `_table.mojo` (`ColumnTable`, `ColumnSchema`),
`_target.mojo` (TransformedTargetRegressor), `_plumbing.mojo` and `_base.mojo`
(layout and extension traits). The fixed-arity (0–8 entry) constructor and
factory overloads in `_column_transformer.mojo` were generated; their
generator has been removed, so edit them consistently by hand. Categorical
column storage is shared; see
[shared surface](shared-surface.md).

## Notebooks

- [plot_column_transformer_mixed_types.ipynb](../notebooks/compose/plot_column_transformer_mixed_types.ipynb)
- [plot_compare_reduction.ipynb](../notebooks/compose/plot_compare_reduction.ipynb)
- [plot_transformed_target.ipynb](../notebooks/compose/plot_transformed_target.ipynb)
