# KNNImputer

Import `KNNImputer` from `moxie.impute`. The implementation uses the verified
integrated `moxie.neighbors` brute-force query engine and its missing-aware Euclidean
metric. Training rows eligible to donate differ for each target feature;
neighbor distances always use the original query values. If no donor has a
defined distance, imputation uses the observed training column mean.

```mojo
var model = KNNImputer(n_neighbors=2, weights="distance")
model.fit(X)
var filled = model.transform(X_new)
```

Run `pixi run build` from the family root, then `builds/knn/knn` for a complete
example. `pixi run test` runs native contracts and isolated consumer probes;
`pixi run parity` compares against the pinned local scikit-learn source.

## Inputs and configuration

`KNNImputer[dtype=DType.float64]` accepts nonempty rank-two NuMojo NDArrays of
its selected dtype, Float32 or Float64, including strided views. Outputs have
the same dtype and row order. `KNNImputer[DType.float64]` also accepts integer
and Boolean NDArrays through the concrete `fit`, `fit_named`, `transform` and
`fit_transform` methods. They promote values to Float64 before masking, as
scikit-learn's `FLOAT_DTYPES` validation does. Boolean values become 0 and 1,
so use a Float64 marker of 0 to treat false as missing or 1 to treat true
as missing. A NaN marker treats every Boolean cell as observed. Generic
composition uses the associated Float64 input and output types. Categorical
arrays, other cross-dtype array calls, sparse arrays and Python
dataframe integration are outside this API's scope.
Infinite input values are rejected. A finite missing marker also rejects NaN
input values, matching scikit-learn validation.

| Parameter | Default | Supported values |
| --- | --- | --- |
| `missing_values` | `MissingValue[dtype]()` (NaN) | NaN or a finite numeric marker |
| `n_neighbors` | `5` | Positive integer, capped per feature at eligible donor count |
| `weights` | `"uniform"` | `"uniform"`, `"distance"`, `"callable"` |
| `metric` | `"nan_euclidean"` | `"nan_euclidean"`, `"callable"` |
| `copy` | `True` | Ordinary transforms return owned output with either setting. Use `transform_inplace` for mutation. |
| `add_indicator` | `False` | Append indicators for columns missing during fit |
| `keep_empty_features` | `False` | Drop fit-empty columns, or keep and fill with zero |

`fit`, `fit_transform`, `transform`, `get_params`, `set_params`,
`get_feature_names_out`, `__sklearn_clone__` and `__sklearn_is_fitted__` are
implemented. `fit_named(X, names)` supplies native feature-name metadata,
including for integer and Boolean arrays accepted by the Float64 specialization.
`fit`, `fit_transform` and `transform` also accept a numeric
`ColumnTable[dtype]` with the estimator's selected floating dtype. The table
can store columns separately as Float32, Float64, Int64 or Boolean. KNNImputer
gathers these columns in schema order and converts them to `dtype` before
missing-value masking. The dtype parameter controls conversion even when
scikit-learn would infer a different dtype from the input columns.
`fit` and `fit_transform` record the table's names in `feature_names_in_`.
`transform` checks those names in order during table replay. Array inputs are
positional, and a subsequent array fit clears the names.
`fit` and `fit_transform` accept an ignored optional target `y`.
`get_params()` returns the typed `KNNParams` record (`copy_input` stores `copy`);
`set_params` accepts that record or keyword updates and clears fitted state.
To clear an optional callback, use the typed record. Fitting replaces learned
state; a failed fit preserves the last successful state. Cloning copies only
configuration, whereas copying the fitted struct preserves its learned state.

Learned public attributes are `n_features_in_`, optional `feature_names_in_`,
and optional `indicator_`. Training data and missing masks are owned snapshots.
Unfitted operations and invalid configuration raise clear Mojo `Error`s.

Use `model.transform_inplace(X)` to write imputed values into a writable
Float32 or Float64 NDArray of the estimator's dtype, including nonoverlapping
strided views. NuMojo creates shared views as read-only. Enable writes only
when you control the backing storage and intend to mutate it.
This explicit operation returns no array. It requires all
features to be retained and `add_indicator=False`. Kept fit-empty columns
are set to zero. Distances use a snapshot of the original query, so earlier
writes cannot affect later neighbor searches. If a metric or weights callback
raises during imputation, values written so far remain in the input.

## Labeled output

Use `fit_transform_table(X)` and `transform_table(X)` to return an owned
`ColumnTable` with positional rows. These methods accept the dense arrays and
numeric tables described above. Integer and Boolean arrays passed to
`KNNImputer[DType.float64]` produce Float64 tables. Fitting from a table
records its column names and replay with another table checks those names in
order. Fitting from an array uses generated names `x0`, `x1`, and so on.
Output names must be unique, including any appended `missingindicator_` names.

KNNImputer also implements `ConfigurableTransformOutput`. Use
`set_output(transform="table")` to select an owned native table and
`set_output(transform="default")` to select an owned NDArray.
`set_output()` leaves the current mode selected. The runtime methods
`fit_transform_output(X)` and `transform_output(X)` return a typed
`Variant[NDArray[dtype], ColumnTable[dtype]]` for the same inputs as the
fixed-return methods. Fits, parameter updates, and clones retain the selected
mode. Ordinary `fit_transform` and `transform` still return arrays, including
when called by a typed Pipeline. Native tables use positional rows and the
supported mode names are `"default"` and `"table"`.

With `keep_empty_features=True`, the table labels every retained zero-filled
column in input order, then appends indicator columns. The pinned sklearn
pandas output raises for this case because its feature-name list omits the
retained empty columns. Native `get_feature_names_out()` preserves that
reference list, so use the table's schema for its actual column names.

## Native callback interface

Callbacks use the neighbors project's statically typed traits:
`KNNImputer[dtype, M, W]`, where `M` conforms to `DenseMetric` and `W` to
`NeighborWeights`. Pass `metric="callable", metric_callback=M(...)` or
`weights="callable", weights_callback=W(...)`. Default types are
`Metric[dtype]` and `BuiltinWeights`. Callback objects must be copyable.

A metric supplies `dtype`, `validate_features(n_features)` and
`distance(x, i, y, j)`. It receives full-width normalized matrices and row
indices; all configured missing markers have become NaN. Distances must be
nonnegative or NaN (undefined). This adapts Python's
row-array callback and `missing_values` keyword to the shared native trait.
A weights callback supplies `apply(distances, offsets)` and returns a rank-one
Float64 NDArray of the same length. Each call describes one receiver's selected
neighbors with offsets `[0, k]`. Distances are sorted ascending, with NaNs last.
NaN weights become zero; infinite callback weights raise an explicit error.
Unlike builtin uniform weights, custom weights may include donors whose
distance is NaN. All-NaN distances bypass weighting and use the column mean.
Callbacks depending on a Python batch shape or argpartition order require
adaptation; arbitrary Python callables are not accepted.

## Reference details and numerical differences

The reference is scikit-learn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. Native equal-distance boundaries
select the earliest eligible fitted row; scikit-learn's argpartition does not
promise this tie order. Tests separately assert the native deterministic rule.

The shared metric sums squared differences over jointly observed coordinates.
Scikit-learn uses a norm expansion that can lose Float32 precision for almost
equal rows. Differential tests require Float64 agreement within `3e-12` and
Float32 agreement within `3e-6` (absolute and relative) against the reference
run on the same Float32 inputs promoted to Float64. They also record differences
from the reference's native Float32 result, which can exceed ordinary rounding
tolerance because distance weighting amplifies cancellation. Identical neighbor
selection at numerical ties is not promised. The suite checks exact output
shapes and feature names against the original-dtype reference.
Boolean cases cover contiguous, column-strided and reversed views, the NaN
marker and both Boolean markers, and compare native table labels with pandas
output from the reference.

At the pinned revision, `get_feature_names_out` excludes fit-empty features
even when `keep_empty_features=True` retains zero-valued output columns. This
reference behavior is preserved and explicitly tested; in that case the name
count can differ from the output width.

The implementation bounds receiver batches to 128 and reuses neighbor search,
metric and builtin weighting code. It makes no benchmark-based performance
claim. See the [IterativeImputer API](../../iterative/docs/api.md) for iterative imputation.
