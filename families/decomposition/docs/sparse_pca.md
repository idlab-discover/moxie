# Dense SparsePCA and MiniBatchSparsePCA

`SparsePCA[dtype]` and `MiniBatchSparsePCA[dtype]` accept finite, nonempty
rank-2 NuMojo arrays. Select `DType.float32` or `DType.float64` at compile
time. The default is Float64. Inputs are borrowed and fitted arrays are owned.

```mojo
from moxie.decomposition import SparsePCA, MiniBatchSparsePCA

var model = SparsePCA[DType.float32](3, alpha=0.5, random_state=7)
var codes = model.fit(X).transform(X_test)
var reconstruction = model.inverse_transform(codes)

var online = MiniBatchSparsePCA[DType.float32](3, batch_size=5, random_state=7)
var train_codes = online.fit_transform(X)
```

Both estimators center the columns, learn sparse codes from the transposed
training matrix, and normalize each nonzero loading to unit length.
`n_components=None` uses the number of input features. Both support `"lars"`
and `"cd"` via the [batch](dictionary.md) and [online](online_dictionary.md)
dictionary engines. Batch fitting orients each component so its first
maximum-magnitude loading is nonnegative. Supply both `U_init`
(samples × components) and `V_init` (components × features) to warm-start
the batch solver. Constructor and parameter snapshots own copies of these
arrays. Mini-batch fitting uses feature rows of the transposed input as its
batches and exposes the dictionary engine's shuffle and early-stopping
controls. Its optional thin callback receives the zero-based step, a borrowed
dictionary array, and the mean batch cost.

Fitted state includes `components_` (components × features), the rank-one
`mean_`, and integer `n_components_`, `n_features_in_`, and `n_iter_`.
`SparsePCA.error_` stores the batch objective after each iteration as
`List[Float64]`. Mini-batch iterations count passes, rounding a partially
completed pass up. Both expose generated feature names, with
`sparsepca` and `minibatchsparsepca` prefixes respectively.

`transform` solves for ridge coefficients against the learned loadings after
subtracting the training mean. `inverse_transform` multiplies by the loadings
and adds the training mean. Both `fit_transform` and `transform` return
a matrix of shape (1, components) for a single sample, where the pinned
ridge helper squeezes the target axis. For positive ridge, the runtime NuMojo
matrix products build the smaller primal or dual system and mojo-linalg
Cholesky solves all right hand sides together. A failed positive-definiteness
check falls back to an SVD of the rectangular design. Zero ridge uses the minimum-norm
mojo-linalg least-squares solution with a relative cutoff of dtype epsilon
times the larger design dimension. This avoids squaring the condition number
of a singular or nearly singular design. Scikit-learn starts with normal
equations at zero ridge and uses a solver-dependent cutoff on failure, so
nearly rank-deficient projections can differ. Numax's static Cholesky and
solve require compile-time extents for the public multi-target solve. The existing
Numax PCA adapter runs on Mojo 1.1 and the locked runtime here uses Mojo 1.0.

Use `model.set_params(alpha=0.5, max_iter=100)` to update named parameters, or
call `get_params()`, edit the typed record, and pass it to
`set_params(params)`. Both overloads return a mutable borrow for chaining.
Omitted keywords preserve their settings. For optional parameters, wrap the
new value in `Optional`, as in `model.set_params(n_components=Optional(3))`.
To clear an optional setting, pass an empty inner optional, as in
`model.set_params(n_components=Optional(Optional[Int]()))`. For a callback
update, assign the function to a variable with the same type as
`model.callback` before wrapping it in `Optional`. Named warm-start updates
copy the supplied arrays. Fit replaces learned state on success and clone
retains configuration only. Fixed integer seeds are reproducible. `n_jobs`
follows the serial dictionary engines, and `verbose` is an integer. The native
Float32 API preserves Float32 when batch SVD initialization pads
overcomplete factors. The pinned reference promotes those arrays to Float64
with default-dtype zero padding. Output configuration supports `None` and
`"default"`. Inputs and outputs use native arrays.

The [contracts](../tests/sparse_pca/contracts.mojo) cover parameter ownership,
clone/refit, feature names, strided input, dtype, validation and rank-deficient
projection. [Pinned differential checks](../tests/sparse_pca/parity.py) cover
each dtype and method, warm starts, default and overcomplete ranks, stopping,
callbacks, normalization and ridge transforms on training and held-out data.
Single-sample training checks include a single feature and multiple loadings.
They compare against scikit-learn `4358542a1bd39af2e7e1cbace8b9fed067473c5b`
with relative and absolute tolerances of `2e-7` (Float64) and `3e-4` (Float32)
for combined dictionary, normalization and solve rounding. Counts and feature
names are compared exactly.
