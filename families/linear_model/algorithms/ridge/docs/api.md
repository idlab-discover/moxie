# Ridge, RidgeClassifier, ridge_regression (dense)

Ports of `sklearn.linear_model.Ridge`, `RidgeClassifier` and `ridge_regression`
(reference 4358542a1b) for dense Float32/Float64 NuMojo arrays.

```mojo
from moxie.linear_model import Ridge, RidgeClassifier, ridge_regression, ClassWeight
var model = Ridge(alpha=1.0, fit_intercept=True, solver="auto", tol=1e-4)
model.fit(X, y)                      # y (n,) or (n, k); fit(X, y, sample_weight=w)
var clf = RidgeClassifier[DType.float64, DType.int64](class_weight=ClassWeight.balanced_weights())
clf.fit(X, labels)                   # integer labels (n,) or 0/1 indicators (n, L)
var result = ridge_regression(X, y, 1.0, return_intercept=True,
                              return_n_iter=True, random_state=42)
```

Constructor defaults follow sklearn: `alpha=1.0` (`ScalarOrVector`: a Float64
or one value per target), `fit_intercept=True`, `copy_X=True`,
`max_iter=None`, `tol=1e-4`, `solver="auto"`, `positive=False`,
`random_state=None`; RidgeClassifier adds `class_weight=None`.

Learned: `coef_` ((p,) for a single target/binary problem, else (k, p)),
`intercept_` ((k,); length one for a single target), `n_iter_` (per-target
iterations for LSQR, SAG and SAGA, otherwise None), `solver_` (resolved solver, `"svd"` after a
singular Cholesky fallback), `n_features_in_`; RidgeClassifier also `classes_`
and `decision_function`. `ridge_regression` returns `RidgeRegressionResult`
(`coef`, optional `n_iter`, optional `intercept`).
`return_intercept=True` fits an unpenalized intercept directly with `solver="sag"`
and selects that solver when `solver="auto"`. The returned intercept is a vector
with one entry per target, including for a single target.

`get_params()` returns the typed `RidgeParams`/`RidgeClassifierParams` record
and `set_params(record)` replaces the configuration. Keyword `set_params`
updates the supplied constructor fields for either estimator. For example,
`model.set_params(copy_X=False, random_state=0)` changes both settings
in place. A supplied value cannot reset an Optional to None, so use the
record for that. `clone` copies the configuration into an unfitted estimator.

## Solvers

| solver | Implementation |
| --- | --- |
| auto | Cholesky for ordinary dense fits, L-BFGS-B with `positive=True`, SAG with `return_intercept=True` |
| cholesky | Float64-accumulated Gram + mojo-linalg Cholesky; dual (kernel) form when n_features > n_samples; singular -> svd (lstsq for a shared alpha in dual form) |
| svd | mojo-linalg SVD, s > 1e-15, d = s/(s^2+alpha) |
| lsqr | mojo-linalg damped LSQR (damp = sqrt(alpha), atol=btol=tol, iter_lim=max_iter) |
| sparse_cg | mojo-linalg CG on X^T X + alpha I, or X X^T + alpha I when n_features > n_samples (max_iter ignored there, as sklearn) |
| lbfgs | mojo-optimize L-BFGS-B (ftol=gtol=tol, bounds [0, inf)) for positive=True |
| sag, saga | Dense stochastic average gradient with squared loss, direct sample weighting, and a default limit of 1000 epochs |

## Mojo adaptations

- Labels are integer-valued numeric arrays (`label_dtype` defaults to Int64).
  Use the `DType.bool` label specialization for a Boolean vector or
  single-column target. Classes sort false before true and predictions
  retain the label dtype. Explicit `class_weight` dictionaries use Int keys
  (0 for false, 1 for true). Multilabel indicators use an integer dtype
  and support balanced class weighting. This lets the typed `classes_`
  array hold all column indices. String labels are unsupported.
- SAG and SAGA accept signed finite weights. Solvers that rescale by the square
  root of the weights require nonnegative weights. The estimators accept scalar
  or vector weights, and `ridge_regression` takes an optional weight vector.
- `intercept_` is always an array; `copy_X` never mutates inputs.
- Iterative solvers run in Float64 for Float32 data. SAG/SAGA apply dense updates
  eagerly, so roundoff can affect the stopping epoch. Native Ridge reports the
  epoch count through `n_iter_` and omits Python's convergence warning.
- SAG/SAGA use integer `random_state` seeds or Moxie's process-wide stream for
  `None`. An integer repeats the sampling sequence for each target and fit.

## Performance baseline

`pixi run python tools/benchmark.py` -> `benchmarks/ridge_fit.json`. Single
thread, Ryzen 9 5950X: 200x10 fits take ~0.1 ms for cholesky/lsqr/sparse_cg
(sklearn 0.4-0.8 ms, dominated by Python overhead); 2000x50 cholesky 7 ms vs
0.8 ms, lsqr 5 ms vs 1.3 ms; the scalar Jacobi `svd` solver is the slowest.

Scalar `sample_weight` expands to the input dtype. Column-vector class
labels have the same classes and vector predictions as rank-one labels.
`get_classes()` returns an owned copy of the fitted `classes_` array.
`score` validates weight shapes/finiteness before accessing their entries.
