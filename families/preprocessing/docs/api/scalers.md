# StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler and helpers

Conventions: [api.md](../api.md). Source: `src/moxie/preprocessing/_scalers.mojo`.

| Name | Native signature |
| --- | --- |
| `StandardScaler[dtype]` | `StandardScaler(*, copy=True, with_mean=True, with_std=True)` |
| `MinMaxScaler[dtype]` | `MinMaxScaler(feature_range=(0, 1), *, copy=True, clip=False)` |
| `MaxAbsScaler[dtype]` | `MaxAbsScaler(*, copy=True, clip=False)` |
| `RobustScaler[dtype]` | `RobustScaler(*, with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0), copy=True, unit_variance=False)` |
| `scale` | `scale(X, *, axis=0, with_mean=True, with_std=True, copy=True) -> NDArray` |
| `minmax_scale` | `minmax_scale(X, feature_range=(0, 1), *, axis=0, copy=True) -> NDArray` |
| `maxabs_scale` | `maxabs_scale(X, *, axis=0, copy=True) -> NDArray` |
| `robust_scale` | `robust_scale(X, *, axis=0, with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0), copy=True, unit_variance=False) -> NDArray` |

```mojo
from moxie.preprocessing import StandardScaler, RobustScaler, minmax_scale

var scaler = StandardScaler()
scaler.partial_fit(batch1)
scaler.partial_fit(batch2, sample_weight=w2)   # NDArray weights, or a Float64
var Z = scaler.transform(X)
print(scaler.n_samples_seen_.value())          # raises if counts differ by feature
scaler.transform_inplace(X)                    # copy=False: no allocation

var rows = minmax_scale(X, (-1.0, 1.0), axis=1)
var robust = RobustScaler[DType.float32](unit_variance=True)
```

## Behavior

Learned attributes follow sklearn's dtypes: StandardScaler `mean_`, `var_` and
`scale_` are Float64 (and `None` when the corresponding statistic is not
computed); MinMaxScaler and MaxAbsScaler attributes keep X's dtype;
RobustScaler `center_` keeps X's dtype and `scale_` is Float64. NaN is ignored
when fitting and kept when transforming; infinity is rejected. Near-constant
features (scale below 10*eps) are scaled by 1. `scale` uses input-precision
statistics with sklearn's two residual-mean correction passes. Signed sample
weights are accepted; all-zero weights raise.

## Native adaptations

* `n_samples_seen_` is a `SampleCount` record: `values` holds one Float64 count
  per feature, `is_scalar` is True when sklearn would store a scalar (counts
  agree across features), and `is_integer` marks sklearn's int64 count (neither
  centering nor scaling, unweighted). `value()` returns the scalar.
  MinMaxScaler and MaxAbsScaler keep sklearn's `Int` count.
* Weights are an `NDArray[dtype]` overload or a scalar `Float64` overload of
  `fit`/`partial_fit`; a scalar is never expanded to a vector.
* `copy` is recorded but borrowed inputs are never modified;
  `transform_inplace` / `inverse_transform_inplace` implement copy=False.
  Both borrowing methods accept a `copy` argument for parity and return owned
  results for every value.
* StandardScaler `partial_fit` raises `ValueError` if `with_mean`/`with_std`
  change between calls in a way that makes the stored moments incompatible
  (sklearn fails or ignores it); call `fit` to restart.
* The functions accept 1-D vectors (axis 0 only for `scale`) and return the
  input's rank.

## Labeled scaler output

StandardScaler, MinMaxScaler, MaxAbsScaler, and RobustScaler implement
`LabeledTransformer`. Use `fit_transform_table` and `transform_table` for
the typed Mojo counterpart of sklearn's `set_output(transform="pandas")`.
Both methods return an owned `moxie.compose.ColumnTable[dtype]` with the
scaled values in input row order. `ColumnTable` stores column names and
dtypes and uses positional rows.

```mojo
from moxie.compose import ColumnTable
from moxie.preprocessing import StandardScaler

var scaler = StandardScaler()
var training = ColumnTable(X_train, ["mass", "height"])
var scaled_train = scaler.fit_transform_table(training)
var scaled_test = scaler.transform_table(ColumnTable(X_test, ["mass", "height"]))
```

An ordinary `fit` also accepts a `ColumnTable` backed by a dense numeric
matrix. Select the numeric columns first when working with a mixed table.
Table inference checks the names and their order when fit recorded names.
Fitting an unnamed matrix generates `x0`, `x1`, and so on. Dense callers can
also use `fit_named` to supply their own names. A clone starts unfitted.
The table constructor copies the scaled matrix into owned table storage.

### Runtime output selection

All four scalers implement `ConfigurableTransformOutput`. Select an owned
native table with `set_output(transform="table")`. The default mode returns an
owned `NDArray`, and `transform=None` preserves the current setting. An unfitted
clone retains the setting, as does a refit. `transform_output` and
`fit_transform_output` return `Variant[NDArray[dtype], ColumnTable[dtype]]`.
Both methods accept arrays and homogeneous numeric tables. StandardScaler
also accepts `sample_weight=weights` with positional `fit_transform_output`.
With positional array input, its `transform_output(X, copy=...)` and
`transform_table(X, copy=...)` use the same copy request as `transform`.
Both flag values produce owned results and preserve the input. A pipeline
ending in StandardScaler can route that request to either projection.

```mojo
var scaler = StandardScaler()
var selected = scaler.set_output(transform="table").fit_transform_output(training)
ref scaled_train = selected[ColumnTable[DType.float64]]
```

Use `transform` and `fit_transform` for statically typed arrays, or
`transform_table` and `fit_transform_table` for statically typed tables.
`"table"` corresponds to sklearn's `"pandas"` mode and requires unique column
names. The native table uses positional rows. Unsupported output modes raise
at `set_output`.

## Sample-weight requests

`StandardScaler.set_fit_request(sample_weight=...)` and
`set_partial_fit_request(sample_weight=...)` configure independent requests
for a parent to resolve. They accept `True`, `False`, `None` or a string alias.
Omitting the keyword retains the previous request. The fluent setters return a
mutable borrow. Requests start unset, survive cloning and refits, and leave
direct weighted calls independent of routing.

Use `get_metadata_routing()` for the fit request and
`get_partial_fit_request()` for the incremental request. Both return owned
snapshots through the [shared request traits](../../../../docs/interfaces.md#sample-weight-requests).
A parent validates its incoming metadata keys, calls `route(metadata)` with
a typed dictionary and forwards a resolved value to the weighted overload.
Native requests are always available.

A matrix-backed `ColumnTable(X, names)` accepts keyword-only `sample_weight`
in `fit`, `fit_transform`, `fit_transform_table`, and `fit_transform_output`.
Pass a vector with one weight per row in the scaler's dtype or a scalar
`Float64` to broadcast without allocating a weight vector. The training
methods record the input column names and send the optional target and
weights to fit callbacks. Native callbacks receive scalar weights separately
from vector weights.
Choose `fit_transform` for an array, `fit_transform_table` for an owned,
labeled table, or `fit_transform_output` for the container selected by
`set_output`.

```mojo
var scaled = scaler.fit_transform_table(training, sample_weight=row_weights)
```

`StandardScaler.partial_fit` also accepts matrix-backed tables and an optional
target. Omit `sample_weight` for uniform weights, pass an `NDArray[dtype]` with
one weight per row, or pass a scalar `Float64` to broadcast without allocating
a weight vector. The first batch determines whether feature names are stored.
Later named batches must match the stored names in order. Calls can mix named
tables and positional matrices without changing the initial naming convention.
The native API accepts those calls silently, where sklearn emits a warning.
A fresh `fit` replaces both the accumulated statistics and the names.

```mojo
var online = StandardScaler()
online.partial_fit(first_batch)
online.partial_fit(next_batch, sample_weight=next_weights)
```

## Transform copy requests

`StandardScaler.set_transform_request(copy=...)` and
`set_inverse_transform_request(copy=...)` follow the same update and clone
rules as the sample-weight setters. Get independently owned requests through
`get_transform_request()` and `get_inverse_transform_request()`. A parent can
validate its keys and resolve each request with `route(metadata)` on a
`Dict[String, Bool]`. A resolved `False` is a present Boolean value.

```mojo
_ = scaler.set_transform_request(copy="scale_copy")
var metadata: Dict[String, Bool] = {"scale_copy": False}
var copy = scaler.get_transform_request().route(metadata)
var Z = scaler.transform(X, copy=copy)
```

Calling a borrowed transform always yields an owned array. A caller with
mutable input can select `transform_inplace` or `inverse_transform_inplace`
for an in-place operation. StandardScaler implements
`TransformCopyRequestProvider` for forward transforms and
`InverseTransformCopyRequestProvider` for inverse transforms. The
[supervised Pipeline projection methods](../../../../docs/pipeline/sequential.md#supervised-predictors-with-transforms)
and [transformer Pipeline inverse transforms](../../../../docs/pipeline/sequential.md#transformer-only-pipelines)
forward their respective requests from a Boolean metadata dictionary.

## Fit callbacks

`StandardScaler.set_callbacks(*callbacks)` replaces the scaler's fit callbacks
and returns a mutable borrow of the scaler. Call `set_callbacks()` to clear
them. Each callback is a native `StandardScaler[dtype].FitCallback` with
the following signature.

```mojo
from moxie.preprocessing import StandardScaler
from numojo import NDArray

def log_fit(
    scaler: StandardScaler[], completed: Bool, X: NDArray[DType.float64],
    y: Optional[NDArray[DType.float64]],
    sample_weight: Optional[NDArray[DType.float64]],
    scalar_weight: Optional[Float64],
) raises:
    if completed:
        print("Fitted features:", scaler.n_features_in_)

var scaler = StandardScaler()
_ = scaler.set_callbacks(log_fit)
_ = scaler.fit(X)
```

Callbacks run in registration order after validating `X`
(`completed=False`) and after committing fitted attributes
(`completed=True`). The hook borrows the scaler and batch values. Vector
weights are exposed as a read-only view and scalar weights are passed
as a Float64. Each `fit` or `partial_fit` invokes one pair of events.
The same hooks run when a composition fits the configured scaler, including
through a clone. Cloning copies callback registration independently of fitted state.

A raised begin hook aborts the update and preserves any prior fitted state,
which a begin hook can still inspect during a refit. A raised end hook
propagates after the update has been committed. Mojo uses noncapturing
functions and a phase flag for the two fit-task notifications.

Use `set_lifecycle_callbacks(*callbacks)` to receive setup and teardown as well
as the fit-task notifications. A `StandardScaler[dtype].FitLifecycleCallback`
uses the same signature as above with `completed: Bool` replaced by
`context: StandardScaler[dtype].FitContext`. The context provides the phase
(`"setup"`, `"begin"`, `"end"`, or `"teardown"`) and describes the scaler's
local root task (`task_name = "fit"`, `task_id = 0`, `max_subtasks = 0`)
for both `fit` and `partial_fit`. Each phase receives the borrowed batch
arguments, including setup and teardown. Either setter replaces the full
registration, and either setter clears it when called with no callbacks.

Each phase runs in registration order. Setup follows feature matrix validation
and precedes begin. Weight shape validation follows begin. Teardown runs for
every callback whose setup started, even when setup, fitting, or another
teardown raises. Teardown can inspect the committed state after a successful
fit. If several phases raise, one Mojo
`Error` reports the initial failure followed by the teardown errors.
A shared callback context for meta-estimators and propagation from parent
callbacks remain open.

## Memory

Measured by `pixi run memory` (`algorithms/scalers/tests/memory/acceptance.py`),
for n rows, p features and d bytes per element:

| Operation | Additional live storage |
| --- | --- |
| Every `fit`/`partial_fit` except RobustScaler, weighted or not | O(p) state |
| RobustScaler fit | O(p) state plus one 8*n-byte Float64 column |
| Copying transforms, inverses and axis-0 functions | the n*p*d result plus O(p) |
| `*_inplace` methods | O(p) state |
| `scale(axis=1)` | result plus three n-element vectors |
| `minmax_scale` / `maxabs_scale` / `robust_scale` with axis=1 | result plus two n-element vectors (Float64 for robust) |

Masks, casts, broadcast weights and residual tables are never materialized,
and axis=1 functions read borrowed transposed views. The gate allows 32 MiB of
fixed overhead, because the Mojo runtime keeps up to about 24 MiB of freed blocks
resident. It also rejects a deliberate full-table temporary.

## Parity

`tests/parity/test_scalers.py` runs 1,501 checks on Float32/Float64 Gaussian,
ill-conditioned, NaN, all-NaN column, constant, single-row, overflow and tall
inputs. Coverage includes every `with_mean` and `with_std` combination and
batched partial fits with array, signed, and scalar weights. It also includes
cloned routing requests for weights and copy flags, labeled output for all
four scalers, Fortran-order and negative-stride views, three clipped feature
ranges, five robust configurations, and functions on both axes and on vectors. Error
checks cover invalid input, unfitted estimators, and feature-count mismatches.
Tolerances: learned statistics rtol 1e-11. Transforms use Float64 rtol 1e-11
and Float32 rtol 2e-6. Weighted transforms add, per column, the
recursive-summation bound n*eps*sum|w x|/|sum w|/scale, because sklearn's
weighted sum is a BLAS matmul whose order and FMA use depend on the BLAS build.
