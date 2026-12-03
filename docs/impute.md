# Imputation (`moxie.impute`, mirrors `sklearn.impute`)

All four public names of `sklearn.impute` are implemented in pure Mojo for
dense input: `SimpleImputer`, `MissingIndicator`, `KNNImputer` and
`IterativeImputer` (no experimental opt-in import needed). The floating
estimators take NuMojo rank-2 `NDArray[DType.float32]` or
`NDArray[DType.float64]` selected by a compile-time `dtype` parameter
(default Float64), including strided views, and also accept a numeric
`ColumnTable`. Integer, string and typed categorical data use separate
specializations listed below. Missing markers are NaN by default or a finite
value given as `MissingValue[dtype](value)` (from `moxie.impute._plumbing`).

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `SimpleImputer` | implemented | Float32/Float64; strategies `mean`, `median`, `most_frequent`, `constant`, and native `callable`. Float64 variant also takes Boolean arrays. Sparse input not supported. |
| `MissingIndicator` | partial | Dense Boolean output; `features="missing-only"`/`"all"`; `sparse=True` raises. Accepts float, integer, categorical lists and mixed tables. |
| `KNNImputer` | implemented | `nan_euclidean` or native callable metric; `uniform`/`distance`/native callable weights. Float64 variant promotes integer and Boolean arrays. |
| `IterativeImputer` | implemented | Default BayesianRidge or any typed native regressor; all imputation orders, `n_nearest_features`, bounds, `sample_posterior`. Float64 variant promotes integer and Boolean arrays. |

Native additions:

| Name | Purpose |
| --- | --- |
| `IntegerSimpleImputer[dtype]` | Signed/unsigned 8–64-bit arrays. Returns `Variant[NDArray[dtype], NDArray[DType.float64]]`: integer for `constant`/`most_frequent`, Float64 for `mean`/`median`/`callable`. |
| `StringSimpleImputer`, `StringMatrix`, `StringImputationResult` | String cells (`List[Optional[String]]`, `None` = missing tag, or an exact string sentinel); `most_frequent` and `constant` only. Result keeps text values and Boolean indicators in separate blocks. |
| `MixedStringSimpleImputer` | Like `StringSimpleImputer` but cells are `Optional[Variant[String, Int]]`, reproducing sklearn's integer-zero fill for retained all-empty `most_frequent` columns. |
| `StringMissingIndicator` | Missing indicator for string data and string sentinels. |
| `CategoricalStringImputer`, `CategoricalNumericImputer` | Constant/mode imputation on `List[CategoricalColumn[Domain]]` (one domain per stage) for use before an encoder in a ColumnTransformer. `StringSimpleImputer(...).as_categorical()` builds the string one. |
| `IterativeBound`, `IterativeParams`, `IterativePosteriorRegressor` | Scalar or per-feature bounds, the typed parameter record, and the trait a custom regressor implements (`predict_std`) for `sample_posterior=True`. |
| `Imputer` | Family trait: `UnsupervisedEstimator`, `TransformerMixin`, `FitTransformer`. |

## Usage

```mojo
from moxie.impute import IterativeImputer, KNNImputer, SimpleImputer

var simple = SimpleImputer(strategy="median", add_indicator=True)
var filled = simple.fit_transform(X)

var knn = KNNImputer(n_neighbors=2, weights="distance")
_ = knn.fit(X)
var knn_filled = knn.transform(X_new)

var iterative = IterativeImputer(random_state=17, add_indicator=True)
var train = iterative.fit_transform(X_train)
var test = iterative.transform(X_test)
```

A custom regressor is a type parameter:

```mojo
from moxie.neighbors import KNeighborsRegressor

comptime Regressor = KNeighborsRegressor[DType.float64]
var imputer = IterativeImputer[DType.float64, Regressor](
    Regressor(n_neighbors=10), random_state=0, max_iter=40, tol=1e-2,
)
```

String data:

```mojo
from moxie.impute import StringMatrix, StringSimpleImputer

var cells: List[Optional[String]] = ["blue", None, "red"]
var model = StringSimpleImputer(strategy="most_frequent", add_indicator=True)
var output = model.fit_transform(StringMatrix(cells, 3, 1))
# output.values: StringMatrix, output.indicators: Boolean NDArray (3, 1)
```

## Differences from scikit-learn

- `fit` mutates in place and returns a mutable borrow; parameters are typed
  records. The constructor `copy` is stored as `copy_input` in the record.
  `set_params` clears fitted state; `fill_value=None` must be passed
  explicitly to reset it. Failed fits keep the previous fitted state.
- Ordinary `transform`/`fit_transform` always return owned output, even with
  `copy=False`. For in-place filling call `transform_inplace(X)` on a writable
  floating array (requires all features retained and `add_indicator=False`).
- Callable strategies, metrics and weights are native traits:
  `ColumnStrategy` for SimpleImputer (`__call__(NDArray[float64]) -> Float64`),
  `DenseMetric` and `NeighborWeights` for KNNImputer
  (`metric="callable", metric_callback=...`). Python callables are not accepted.
- `SimpleImputer.statistics_` is Float64; `get_statistics()` returns a typed
  variant (Float32 median array, Float64 array, or exact typed constants with
  `None` for dropped features).
- Dropped-column `UserWarning`s are recorded once per fit in `fit_warnings`
  (sklearn emits them on transform).
- Feature names: `fit_named(X, names)` attaches names to array input; a
  `ColumnTable` fit records its schema names and replay checks them in order.
  Table columns (Float32, Float64, Int64, Bool) are cast to the estimator's
  dtype before masking, so the estimator dtype, not the table's original
  column dtypes, controls conversion.
- Labeled output: `fit_transform_table`/`transform_table` return a native
  `ColumnTable`; `set_output(transform="table"|"default")` plus
  `transform_output`/`fit_transform_output` return a typed variant. Integer
  and mixed-string imputers return named arrays instead of tables.
- KNNImputer breaks equal-distance ties by earliest fitted row and computes
  distances directly over jointly observed coordinates (no norm expansion).
- IterativeImputer: `random_state` is an integer seed or `None`; pass
  `random_state_snapshot=rng.copy()` to start from a specific generator state.
  `random_state_` is an end-of-fit snapshot and `get_random_state()` returns the
  current state. Verbose output omits elapsed times. Regressor fit weights are
  routed with `fit(X, metadata={...})` to regressors that request them.

## Known gaps and numerical limits

- No sparse input or output (`MissingIndicator(sparse=True)` raises).
- No Float16; no pandas/Polars containers or `pd.NA`; no mixed object
  columns with distinguishable sentinels (one category domain per column).
- String imputation has no `inverse_transform`, no numeric strategies, and
  does not parse numeric-looking strings.
- `inverse_transform` (floating and integer) returns Float64 and requires
  `add_indicator=True`; a retained column that is entirely flagged raises the
  reference's `IndexError`.
- Integer `mean`/`median`/`callable` convert to Float64 before masking, so
  adjacent integers beyond 2**53 can compare equal. A rounded integer mode
  outside the Int64/UInt64 range raises instead of wrapping.
- KNN Float32 results can differ from sklearn's Float32 output beyond
  rounding (sklearn's norm expansion loses precision); agreement with
  sklearn on Float64-promoted input is about 3e-6. With
  `keep_empty_features=True`, `get_feature_names_out()` follows the reference
  and omits retained empty columns, so name count can differ from output width.
- `get_metadata_routing` exists only on IterativeImputer. Default
  BayesianRidge has no fit request provider. Weights are forwarded unchanged
  to every feature's regressor, so regressors needing one weight per observed
  row can reject them.
- Known failure: with `add_indicator=True` and labeled output, an input name
  that equals a generated indicator name (e.g. `age` and `missingindicator_age`)
  raises a duplicate-name error after the fitted state has already been
  replaced. Avoid such input names.
- Nystroem + Ridge as the iterative regressor diverges from sklearn on an
  ill-conditioned unscaled Float32 fixture (different round count and fills).
- No native persistence schemas for any imputer.

## Internal structure

Code lives in `src/moxie/impute/`: shared masks and `MissingValue` in
`_plumbing.mojo` / `_base.mojo`; simple, integer, string, categorical and
indicator estimators in `_simple.mojo`, `_string.mojo`,
`_categorical_numeric.mojo` and `_indicator.mojo`; KNN (reusing the
`moxie.neighbors` brute-force engine) in `_knn.mojo`; iterative in
`_iterative.mojo`.

## Notebooks

- [plot_missing_values.ipynb](../notebooks/impute/plot_missing_values.ipynb)
- [plot_iterative_imputer_variants_comparison.ipynb](../notebooks/impute/plot_iterative_imputer_variants_comparison.ipynb)
