# Dense least-angle paths

`moxie.linear_model.lars_path(X, y, *, max_iter=500, alpha_min=0, method="lar",
eps=2.220446049250313e-16, return_path=True, positive=False, precompute=False)`
takes a nonempty `(samples, features)` design and one target vector of length
`samples`. Both must be finite NuMojo arrays of the same Float32 or Float64
dtype. The solver accepts strided views, borrows its inputs, and applies no
centering or intercept. Input correlation is formed by the family
`transpose_product`, which uses a compact working copy and accumulates in Float64.

The typed `precompute` option maps `False` to on-demand column products,
`True` to a computed Gram matrix, and `None` to scikit-learn's `Gram="auto"`
rule (compute the Gram only when samples outnumber features). Pass caller-supplied
`Gram` and `Xy` directly to `lars_path_gram`. The record always includes the
iteration count and diagnostics, replacing `return_n_iter` and verbose output.
Input borrowing removes the need for copy flags.

The direct solver forms the equiangular direction in sample space and uses
strided column products against it and between active columns. With
`return_path=False`, its active-set workspace scales as
`samples + features + min(features, max_iter)^2`, in addition to the initial
correlation calculation. Numax's `linalg.blas.dot` and
`linalg.array.blas.dot` require compile-time vector lengths. NuMojo's
`dot` is excluded for vector inner products by the shared numerical policy.
The runtime column reductions accumulate in the input dtype and use a single
reusable sample-direction buffer. Precomputed mode reuses the family's
`gram_matrix`.

## Sufficient statistics

`moxie.linear_model.lars_path_gram(Xy, Gram, *, n_samples, max_iter=500,
alpha_min=0, method="lar", eps=2.220446049250313e-16, return_path=True,
positive=False)` accepts same-dtype Float32 or Float64 NuMojo arrays, including
strided views. Supply a nonempty vector `Xy = X.T @ y` and a symmetric,
positive semidefinite square matrix `Gram = X.T @ X` for one target.
`n_samples` must be positive. The solver borrows both arrays, so copy flags
are unnecessary.

`method="lar"` computes the least-angle path. `method="lasso"` also drops
features when coefficients cross zero and accepts `positive=True`.
`alpha_min` stops the path at the requested penalty, interpolating the final
knot if necessary. The finite nonnegative penalty and positive finite
Cholesky floor `eps` must fit the input dtype. The solver applies this floor
to Cholesky pivots.

The owned `LeastAnglePathResult` contains these fields.

| Field | Meaning |
| --- | --- |
| `alphas` | Input-dtype vector of length `n_iter + 1`, including the initial knot. With `return_path=False`, a length-one vector holds the endpoint alpha. |
| `active` | List of feature indices in final active-set order. |
| `coefs` | Input-dtype matrix `(features, n_iter + 1)`, in original feature order. With `return_path=False`, an input-dtype vector `(features,)` holds the endpoint and the solver skips storing earlier knots. |
| `n_iter` | Step count, always present in the result. |
| `warnings` | Recorded `FitWarning` values for rejected degenerate pivots and early stopping when Lasso correlations increase. |

The path and decomposition sparse coding share the active-set engine and
mojo-linalg's `triangular_solve_inplace`. Numax's
`linalg.triangular.solve_triangular` requires compile-time extents and
returns a new result. The active set grows at runtime through NuMojo strided
views of the Cholesky factor. The engine consumes the borrowed Gram directly.
Rounding near ties or rank thresholds can change knot or active-set order.

## Lars and LassoLars

`Lars` and `LassoLars` fit dense Float32 or Float64 arrays with shape
`(samples, features)`. Pass a target vector or a matrix `(samples, targets)`
of the same dtype. Each output has its own path. `Lars(n_nonzero_coefs=500)`
uses the least-angle path with a positive step limit. Use a limit at least
as large as the number of features to let every feature enter.
`LassoLars(alpha=1.0, max_iter=500, positive=False)` uses the Lasso path,
including coefficient drops, and can restrict coefficients to be nonnegative.
Both fit an intercept and retain the full path by default. `fit_path=False`
keeps the endpoint and skips storing intermediate coefficients.

`precompute=None` is the default and computes a Gram matrix for tall designs
or multiple outputs. Pass `True` to always compute it or `False` to use the
design directly. The separate `gram` constructor keyword takes precedence
over `precompute` and stores an independent copy. Pass `gram=gram.view()`
to borrow the array for this copy. The optional third argument to
`fit(X, y, Xy)` accepts correlations of shape `(features, targets)` or a
vector for one target. Supply Gram and correlation statistics of the data
as seen by the solver after centering and any jitter. Both `copy_X` settings
preserve caller arrays.

With `jitter` set, a nonnegative Float64 bound controls the uniform noise
added before centering. An integer `random_state` seeds each fit. `None`
uses Moxie's shared random state. Pass a seed or `None` for the native
random-state option. A matrix target follows the reference's
broadcast of one noise vector along the last dimension. This expands a
one-column matrix to `samples` columns and raises when a multi-column
target has a column count different from `samples`. Jitter on a vector
target adds one draw per sample.

- `coef_` and predictions follow the pinned estimator shapes. Full-path
  fitting squeezes a single output. Endpoint-only fitting preserves its
  output axis.
- `intercept_` is always a vector with one element per fitted output,
  including zero intercepts when `fit_intercept=False`.
- `alphas_`, `n_iter_`, `active_`, and `coef_path_` are per-target
  lists even for a single output. `active_` and `coef_path_` are empty
  after an endpoint-only fit.
- `fit_warnings` holds convergence diagnostics in target order. The typed
  parameter record retains the integer `verbose` value. Fits report
  diagnostics through this list.
- `get_params()` returns an owned `LeastAngleParams` record. Use the
  record to reset optional settings to `None` or keyword `set_params`
  for partial updates. Lars uses the record's `n_nonzero_coefs`. LassoLars
  uses its `alpha`, `positive` and `max_iter`. Clone copies only
  configuration. Failed refits
  preserve learned state.

`score(X, y, sample_weight=None)` returns weighted or unweighted
uniform-average R². `fit` uses unweighted least-angle regression.

## LassoLarsIC

`LassoLarsIC(criterion="aic")` selects the first minimum of the AIC or BIC
along the dense Lasso path. Pass a target vector or one-column matrix.
`predict` returns a vector in the input dtype. `coef_` and `alphas_` also
use the input dtype, `alpha_` is a scalar of that dtype, and `intercept_`
is a length-one array. `criterion_` is Float64, with one entry per alpha.
`n_iter_` is an integer and `noise_variance_` is Float64.

The fit estimates noise variance from an intercept-free least-squares fit
of the preprocessed data. `positive=True` uses nonnegative least squares
for this estimate and restricts the Lasso path to nonnegative coefficients.
Supply a finite nonnegative `noise_variance` when
`n_samples <= n_features + fit_intercept`. Zero variance gives NaN criteria
and selects the first knot, as in the reference. The complexity term counts
the coefficients whose magnitude exceeds the machine epsilon for the input
dtype. Residual sums of squares accumulate in Float64.

`precompute=None` computes the Gram matrix when samples outnumber features.
`True` always computes it and `False` uses the design directly. A supplied
`gram` takes precedence and is copied into configuration. Supply the Gram
matrix of the data as seen by the solver after any centering. Both constructor
and fit-time `copy_X` settings preserve caller arrays and feature order.
`verbose` is retained in the typed configuration and path diagnostics are
available in `fit_warnings`. Use the `LassoLarsICParams` record to clear
optional settings, or keyword `set_params` for partial updates. Clone copies
configuration and failed refits preserve learned state. `score` accepts
optional sample weights for R².

Criterion evaluation uses the approved NuMojo rank-2 matrix product with
one coefficient column at a time. This bounds extra prediction storage by
the sample count. Numax's `linalg.blas.matvec` requires static dimensions.
Its dynamic `linalg.blas.matmul` delegates to MAX, whose single-column
CPU kernel requires padding for partial lanes on the locked toolchain.

## Focused validation

Run these checks from the repository root with the locked Mojo 1.0 / MAX 26.5 environment active.

```sh
python families/linear_model/tools/check.py lars-test
python families/linear_model/tools/check.py lars-parity-only
```

The differential oracle loads `_least_angle.py` at scikit-learn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. It compares shapes, dtype,
active-set indices, iterations, diagnostic counts, alphas and coefficient knots
for design and sufficient-statistics paths. Absolute and relative tolerances are `2e-4` for Float32 and `2e-10`
for Float64 to cover rounding in triangular solves and correlation updates,
including accumulated error across repeated feature drops.

Estimator parity uses the pinned `Lars.fit`, `LassoLars`, and
`_preprocess_data`. It checks vector, single-column and multi-column
targets, centered and uncentered fits, runtime and supplied Gram matrices,
supplied correlations, path and endpoint shapes, weighted scores, seeded
jitter, and invalid inputs at the same dtype-specific tolerances. This
allows for rounding in centering, covariance products and predictions.
For direct multioutput cases with `copy_X=False`, the oracle enables copying
so each output sees the original feature order. The native fit preserves
that order and the caller buffer for either copy setting.

```sh
python families/linear_model/tools/check.py lars_ic-test
python families/linear_model/tools/check.py lars_ic-parity-only
```

The information-criterion suite compares both criteria, exact selected knot
indices, iteration counts on stable paths, supplied and OLS/NNLS-estimated variances,
intercept modes, all Gram options, predictions and weighted scores against
the same pinned revision. It covers wide designs, exhausted residual degrees
of freedom, zero variance, invalid inputs and diabetes data. The absolute
and relative tolerances are `2e-4` for Float32 and `2e-10` for Float64
to allow for rounding in least squares, path calculations and residual sums.
The direct-fit oracle enables copying to preserve feature order during
criterion evaluation. On the full rank-deficient Float32 case, rounding
changes the number and values of near-zero knots. The suite compares the
stable prefix, selected model and predictions for that case.
