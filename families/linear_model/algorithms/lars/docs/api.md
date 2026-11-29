# Dense least-angle paths from sufficient statistics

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

## Focused validation

Run these checks from the repository root with the locked Mojo 1.0 / MAX 26.5 environment active.

```sh
python families/linear_model/tools/check.py lars-test
python families/linear_model/tools/check.py lars-parity-only
```

The differential oracle loads `_least_angle.py` at scikit-learn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. It compares shapes, dtype,
active-set indices, iterations, diagnostic counts, alphas and coefficient
knots. Absolute and relative tolerances are `2e-4` for Float32 and `2e-10`
for Float64 to cover rounding in triangular solves and correlation updates,
including accumulated error across repeated feature drops.
