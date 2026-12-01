# Dense multi-task coordinate regression

`MultiTaskElasticNet[dtype]` and `MultiTaskLasso[dtype]` fit all target
columns together. For centered or weighted data, the coordinate solver shrinks
the vector of coefficients for each feature as one group. The objective adds
`alpha * l1_ratio * sum_j(norm2(coef[:, j]))` and
`alpha * (1 - l1_ratio) * sum(coef**2) / 2` to the sum of squared residuals
divided by twice the sample count. MultiTaskLasso fixes the
ratio at 1. MultiTaskElasticNet defaults to 0.5.

Both estimators default to Float64, `alpha=1`, `fit_intercept=True`,
`copy_X=True`, `max_iter=1000`, `tol=1e-4`, `warm_start=False`,
`random_state=None`, and `selection="cyclic"`. Use `selection="random"`
with an integer seed for repeatable feature selection. A missing seed uses
Moxie's shared random state. The implementation uses the pinned reference's
block updates, early dual-gap check, and Gap Safe screening. [Multiresponse block
descent](https://arxiv.org/abs/1311.6529v1) and [Gap Safe
screening](https://arxiv.org/abs/1703.07285v2) describe the underlying methods.

- Inputs are Float32 or Float64 NuMojo matrices with rows for samples. Targets
  require shape `(samples, tasks)`, including `(samples, 1)` for a singleton
  task. X and y use the same compile-time dtype. Strided inputs are accepted.
- `fit` accepts a nonnegative finite weight vector with positive mass. Weights
  are normalized to sum to the sample count. Scalar fit weights are ignored,
  following the pinned reference.
- `coef_` has shape `(tasks, features)`. `intercept_` has shape `(tasks,)`,
  including an all-zero vector when intercept fitting is disabled. `predict`
  returns a same-dtype `(samples, tasks)` matrix. `score` is uniform-average
  R² and accepts optional sample weights.
- `n_iter_` counts completed sweeps and can be zero. `dual_gap_` reports the
  solver gap divided by the sample count. `eps_` is the solver's unnormalized
  gap threshold. The native `converged_` flag records the stopping outcome in
  place of a Python convergence warning.
- Both settings of `copy_X` preserve caller data. Training owns its centered,
  rescaled and feature-contiguous working storage. Fit and parameter updates
  return the mutable estimator borrow. Clone retains configuration and starts
  unfitted. A warm fit starts from an independent coefficient copy, requires
  the same feature and task counts, and publishes new state after a successful
  solve. Set `warm_start=False` to fit a new shape. Use a typed parameter record
  to reset `random_state` to `None`.
- Float reduction order and backend arithmetic can change iteration counts
  near stopping cutoffs. The residual and weights use selected-dtype storage.
  A nonfinite objective or coefficient result raises an error.

The solver uses NuMojo transpose for compact feature and target columns, stdlib
`hypot` for task group norms, and the family dual-gap calculation. Numax
`linalg.blas.dot`, `nrm2`, and `axpy` and their fixed-size array overloads
require compile-time vector lengths. Tensor `axpy` returns a new vector.
Fused residual updates and correlations use runtime sample counts and operate
over existing compact storage without allocating in the update loop.

For fold selection and refit, use
[`MultiTaskLassoCV` or `MultiTaskElasticNetCV`](../../coordinate_cv/docs/api.md#multitasklassocv-and-multitaskelasticnetcv).
Sparse input follows the family-wide sparse deferral.

## Matrix target paths

Call `enet_path(X, y, l1_ratio=0.6)` or `lasso_path(X, y)` with a target
matrix of shape `(n_samples, n_tasks)`. Both estimator `path` methods use
the `enet_path` signature and default ratio of 0.5, matching their inherited
scikit-learn method. Pass `l1_ratio=1` to either method for a Lasso path.
Each alpha uses the preceding coefficient matrix as its initial value.
An optional same-dtype `coef_init` matrix has shape `(n_tasks, n_features)`.
Paths borrow inputs and preserve the supplied initial coefficients. A target
matrix with one column retains the task axis in the result. Pass
`sample_weight=weights.view()` to use the normalized weighted objective.
With weights, supply Gram or cross products computed from the
square-root-rescaled design and target.

The automatic grid starts at the largest Euclidean norm of a feature's
correlations across tasks, divided by `n_samples * l1_ratio`. The path
streams those correlations over the same packed columns used by the solver.
Use an explicit grid for `l1_ratio=0`. Positive constraints require a vector
target. Matrix targets always use block residual updates. With Gram
precomputation enabled, an optional `Xy` matrix of shape
`(n_features, n_tasks)` supplies correlations for the automatic grid.
Moxie checks a supplied Gram matrix and skips computing a Gram matrix from
scratch for the block solver. It rebuilds residuals from the carried
coefficients at each alpha. The pinned reference carries residuals in place,
which can affect rounding and the exact stopping sweep.

The [path result and common options](../../elastic_net/docs/api.md#regularization-paths)
describe coefficient axes, sorting, RNG and iteration reporting.

## Focused checks

With the repository's locked Mojo and MAX on PATH, run these from the Moxie
root. The parity check loads the pinned scikit-learn estimator source and compiles
its pinned Cython oracle. The generated Cython copy initializes the sparse-only
`R_sum` argument to `None` so dense calls can pass the Cython initialization
check. Dense calculations never read its contents. The suite uses absolute and relative tolerances of
`3e-5` for Float32 and `2e-10` for Float64 to account for
backend reduction order. Weighted Float32 path gaps add the solver's
stopping threshold, `tol * sum(Y_scaled**2) / n_samples`, to the absolute
tolerance because different reduction orders can stop on adjacent sweeps.
Short capped runs and zero-sweep fits also compare
iteration counts.
Path fixtures also compare Float64 alpha arrays, dtype-preserving
coefficients, and normalized gaps using those tolerances. They cover
automatic and explicit grids, duplicate candidates, supplied correlations,
seeded sweeps, early stopping, and one-column target matrices.

```sh
python families/linear_model/tools/check.py multitask-test
python families/linear_model/tools/check.py multitask-parity-only
python shared/assembly/tools/assemble_family.py --consumer "$PWD" --lock DEPENDENCIES.json --output builds/deps
mojo build -O1 --fp-mode=contract=off -I builds/deps families/linear_model/algorithms/multitask/tests/composition.mojo -o builds/multitask-composition
builds/multitask-composition
```
