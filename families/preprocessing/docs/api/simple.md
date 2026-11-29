# Normalizer, Binarizer, KernelCenterer and helpers

Conventions: [api.md](../api.md). Source: `src/moxie/preprocessing/_simple.mojo`.

| Name | Native signature |
| --- | --- |
| `Normalizer[dtype]` | `Normalizer(norm="l2", *, copy=True)`; norm in l1, l2, max |
| `Binarizer[dtype]` | `Binarizer(*, threshold=0.0, copy=True)` |
| `KernelCenterer[dtype]` | `KernelCenterer()`; learned `K_fit_rows_` (vector), `K_fit_all_` (scalar) |
| `normalize` | `normalize(X, norm="l2", *, axis=1, copy=True) -> NDArray` or `normalize[return_norm=True](X, norm="l2", *, axis=1, copy=True) -> Tuple[NDArray, NDArray]` |
| `binarize` | `binarize(X, *, threshold=0.0, copy=True) -> NDArray` |
| `add_dummy_feature` | `add_dummy_feature(X, value=1.0) -> NDArray[float64]` |

```mojo
from moxie.preprocessing import Normalizer, normalize

var unit_rows = normalize(X, "l1")
var result = normalize[return_norm=True](X, "l2", axis=0)
var unit_columns = result[0]
var column_norms = result[1]
var model = Normalizer("max")
model.transform_inplace(X)                            # no allocation
```

Behavior follows sklearn: zero-norm vectors (norm below 10*eps) are left as is
and their returned norm is 1; Binarizer maps values strictly greater than the
threshold (cast to X's dtype) to 1. NaN and infinity are rejected. Normalizer and
Binarizer are stateless: `transform` works before `fit`, and after `fit` checks
the feature count. KernelCenterer requires a square training kernel and centers
`K(X_test, X_fit)` matrices with `n_fit` columns; feature names are
`kernelcenterer0, ...`. `add_dummy_feature` returns Float64 for Float32 input,
like sklearn's dense `hstack`.

Mojo selects the result type at compile time. Use `normalize[return_norm=True]`
for the tuple and `normalize[return_norm=False]` or `normalize(X)` for the array.
The older runtime keyword still accepts `return_norm=False` and raises with
guidance for `True`. The `normalize_with_norms` helper in
`moxie.preprocessing._simple` also returns the tuple.
Both forms of `normalize` return a new array even with `copy=False`.
`normalize_inplace`, `binarize_inplace` and each estimator's
`transform_inplace(mut X)` implement copy=False without allocating.

Array transforms allocate the result only. Norms and centering use O(1)
(Normalizer/Binarizer) or O(n_fit) (KernelCenterer) extra storage.

## Labeled output

All three estimators accept `fit(table)` and implement `LabeledTransformer`
through `fit_transform_table(X)` and `transform_table(X)`. Pass a Float32 or
Float64 matrix or a same-dtype `ColumnTable` backed by a single numeric matrix.
Labeled results own a copy of the transformed values in the original dtype
and use positional rows. A table fit records column names and checks their
order during table inference. Normalizer and Binarizer preserve the fitted
names or generate `x0, x1, ...` after an array fit. KernelCenterer uses
`kernelcenterer0, kernelcenterer1, ...` for both input forms and still accepts
rectangular test kernels. Labeled inference requires a fit to establish output
names, including for Normalizer and Binarizer.

## Runtime output selection

All three estimators implement `ConfigurableTransformOutput`. Use
`set_output(transform="table")` for native tables or
`set_output(transform="default")` for arrays. Calling `set_output()` keeps
the current selection. Cloning and refitting preserve it.

`fit_transform_output` and `transform_output` accept a dense array or a
same-dtype numeric table and return an owned
`Variant[NDArray[dtype], ColumnTable[dtype]]`. Table input follows the fitted
column order in either mode. Array mode can transform before fit for
Normalizer and Binarizer. Table mode requires a fit to establish names and
uses positional rows with unique column names. The ordinary `fit_transform`
and `transform` methods return arrays in either mode.

## Transform copy requests

All three estimators expose `set_transform_request(copy=...)` and
`get_transform_request()` through the shared
[copy request contract](../../../../docs/interfaces.md#transform-copy-requests).
The setter accepts `True`, `False`, `None`, or an alias. Omitting the keyword
keeps the previous request. Requests start unset and survive fitting and
unfitted cloning. The getter returns an independently owned request.

A transformer Pipeline can forward a resolved copy flag to `transform`,
`transform_table`, or `transform_output` with dense array input.
Both flag values produce an owned result from borrowed input. Use
`transform_inplace` with mutable input to update the caller's array.

Parity (`tests/parity/test_simple.py`): Float32/Float64 Gaussian, zero-row,
subnormal, wide and single-element inputs; every norm/axis pair with returned
norms; three thresholds; dummy values; linear-kernel centering of training and
test kernels; labeled output values, dtypes and column names; NaN, invalid
norm, non-square and unfitted errors. Tolerances:
Float64 rtol 1e-12, Float32 rtol 4e-6 with atol 1e-6 for cancelling kernels,
because reduction order differs from NumPy's pairwise/SIMD loops.

`tests/pipeline/transforming_parity.py` compares a nested pipeline with all
three copy requests against pinned sklearn for Float32 and Float64.
The native contracts check input preservation and table column names.
