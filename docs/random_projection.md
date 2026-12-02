# Random projection (`moxie.random_projection`, mirrors `sklearn.random_projection`)

`GaussianRandomProjection`, `SparseRandomProjection` and
`johnson_lindenstrauss_min_dim` are implemented in pure Mojo. Both estimators
take a compile-time `dtype` (`DType.float64` default, or `DType.float32`).
The generic trait path uses NuMojo `NDArray[dtype]` (rank 2, any strides,
finite, nonempty), so the estimators compose with Pipeline, FeatureUnion,
ColumnTransformer and typed model selection. Concrete overloads also accept the
family-local `ProjectionMatrix[dtype]`, which stores dense row-major or CSR
data. Components are always held as a `ProjectionMatrix` (CSR for sparse
projections with density below one).

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `GaussianRandomProjection` | implemented | `n_components="auto"`, `eps=0.1`, `compute_inverse_components=False`, `random_state=None`. Dense output. |
| `SparseRandomProjection` | implemented | Same plus `density="auto"`, `dense_output=False`. CSR output only for CSR input, CSR components and `dense_output=False`. |
| `johnson_lindenstrauss_min_dim` | partial | Scalar Float64 or one-dimensional `List[Float64]` (scalar and length-one broadcasting); no general NumPy broadcasting. |

Learned fields: `n_components_`, `n_features_in_`, `components_`,
`inverse_components_` (`Optional`, filled only when caching was requested),
`density_` (sparse only), `fit_warnings`. Methods: `fit`, `transform`,
`fit_transform`, `inverse_transform` (always dense), `get_feature_names_out`,
`get_params`, `set_params`, `copy`. Native additions: `ProjectionMatrix`,
`RandomProjector`, `ComponentCount` (`Variant[Int, String]`),
`ProjectionDensity` (`Variant[Float64, String]`),
`GaussianRandomProjectionParams`, `SparseRandomProjectionParams`.

## Usage

```mojo
from moxie.random_projection import (
    GaussianRandomProjection, SparseRandomProjection, ProjectionMatrix,
)

var X = ProjectionMatrix(3, 4, List[Float64](
    [1.0, 2.0, 0.0, 4.0, 0.0, 3.0, 2.0, 0.0, 4.0, 0.0, 1.0, 2.0]))
var gaussian = GaussianRandomProjection(
    n_components=2, random_state=42, compute_inverse_components=True
)
var projected = gaussian.fit_transform(X)
var reconstructed = gaussian.inverse_transform(projected)

var sparse = SparseRandomProjection(n_components=2, density=0.5, random_state=42)
var sparse_projected = sparse.fit_transform(X.to_csr())  # CSR result
```

`ProjectionMatrix(rows, cols, data)` takes a row-major list;
`ProjectionMatrix[dtype].from_csr(rows, cols, data, indices, indptr)` takes CSR
buffers (unsorted indices and duplicates allowed, duplicates add).
`to_dense()`, `to_csr()` and `transpose()` (dense) return independent storage.

## Differences from scikit-learn

- Typed `Params` records replace dictionaries. `None` in a named `set_params`
  update means "unchanged"; pass the full record to reset `random_state` to
  `None`. Parameter changes apply at the next fit, except `dense_output` and
  `compute_inverse_components`, which apply at inference. Enabling the inverse
  cache after a fit without one raises; refit instead.
- `random_state`: integer seeds restart the native legacy-NumPy MT19937 stream
  each fit (`[0, 2**32-1]`). `None` leases Moxie's process-global stream, which
  advances across fits and estimators and is independent of NumPy. With
  `random_state=None`, `fit(X, rng=state)` borrows a caller-owned
  `RandomState`; combining an integer seed and `rng` raises. Python
  `RandomState` objects are not accepted.
- Explicit expansion (`n_components > n_features`) records one
  `DataDimensionalityWarning` in `fit_warnings` instead of emitting a Python
  warning. In a pipeline, read it from the step.
- An uncached refit clears `inverse_components_`; sklearn keeps the old array.
- `get_feature_names_out` uses the learned `n_components_` in auto mode, where
  the pinned sklearn fails.
- `get_n_features_in()` raises an `AttributeError`-prefixed error before fit.
- CSR column order follows sampling order; SciPy sorts when casting to Float32.
  Values are equivalent.
- No implicit dtype promotion: Float32 estimators need Float32 inputs.

## Known gaps and numerical limits

- No CSC/COO, SciPy sparse objects, nested lists or integer-array input; no
  shared sparse storage.
- No `set_output`, metadata routing, `__sklearn_tags__` or
  `feature_names_in_`.
- Sparse projection supports at most `2**32-1` input features; sizes and JL
  bounds beyond native integer range raise. Nonfinite inputs, parameters and
  results are rejected.
- The pseudoinverse is a scaled one-sided Jacobi SVD in Float64 with cutoff
  `max(shape) * eps(dtype) * largest_singular_value`. It densifies the
  components and is not intended for very large matrices. Without caching,
  each `inverse_transform` recomputes it.
- JL list counts may be fractional and give negative bounds (as in sklearn's
  array domain); scalar counts must be at least one.
- Floating-point coefficients are not promised bitwise identical to NumPy
  across platforms.

## Persistence

`GaussianRandomProjectionSchema[dtype]` and
`SparseRandomProjectionSchema[dtype]` in
`moxie.random_projection_serialization`, used with `save_model` /
`load_model` (see [serialization](serialization.md)). Unfitted models and
fitted models with dense components round-trip, including any cached inverse.
Saving a fitted model with CSR components raises. `fit_warnings` and RNG
stream state are not stored.

## Notebooks

- [plot_johnson_lindenstrauss_bound.ipynb](../notebooks/random_projection/plot_johnson_lindenstrauss_bound.ipynb)
- [plot_lle_digits.ipynb](../notebooks/random_projection/plot_lle_digits.ipynb)
