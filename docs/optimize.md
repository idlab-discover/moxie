# Optimization (`moxie._optimize`)

Private pure-Mojo CPU optimizers on rank-one NuMojo arrays, Float32 or
Float64: unconstrained L-BFGS with a strong-Wolfe line search, SciPy-compatible
L-BFGS-B, and nonnegative least squares. Vendored from mojo-optimize; notices
for the translated SciPy and LAPACK code are in
[../LICENSES/SciPy.txt](../LICENSES/SciPy.txt) and
[../LICENSES/LAPACK.txt](../LICENSES/LAPACK.txt). Consumers include the linear
models, Gaussian processes and the MLP `lbfgs` solver.

```mojo
from moxie._optimize import Config, Objective, LBFGS, LBFGSB, LBFGSBConfig, Status, nnls
```

## Objective

An objective conforms to `Objective`, declares `comptime dtype` and implements

```mojo
def evaluate(mut self, x: NDArray[Self.dtype],
             mut gradient: NDArray[Self.dtype]) raises -> SIMD[Self.dtype, 1]
```

returning the value and filling every gradient entry (L-BFGS pre-fills the
gradient with NaN to detect missing writes). The callback must not mutate
`x`, resize either array or keep a view into them; it may mutate its own state.
Value and gradient are always requested together, so function and gradient
evaluation counts are equal.

## L-BFGS

```mojo
var solver = LBFGS[DType.float64](n, Config(history_size=10, gradient_tolerance=1e-8))
var status = solver.minimize(objective, initial)
if solver.state.has_accepted:
    var solution = solver.state.x.copy()
```

`Config(max_iterations=1000, max_evaluations=15000, history_size=10,
gradient_tolerance=1e-5, function_tolerance=0.0)`. `LBFGS[dtype](n, config,
line_search=LineSearchConfig())` allocates a reusable workspace. Use
`minimize(objective, initial, cancelled=False) -> Int` for a full run, or
`initialize(...)` then `step(...)` while `state.status == Status.ready` to
observe or cancel between iterations. `state` (`EvaluationState`) holds the
accepted `x`, `gradient`, `value`, `has_accepted`, `iterations`,
`evaluations`, `status` and `error_message`; diagnostics are
`history_updates`, `skipped_updates` and `direction_resets`. Treat state
fields as read-only and copy what you keep.

Algorithm: two-loop recursion with `sy/yy` scaling and FIFO history; an update
is skipped when curvature `s'y` is not safely positive; a non-descent
direction resets to steepest descent. The line search (`LineSearch`,
`LineSearchConfig(c1=1e-4, c2=0.9, min_step=1e-20, max_step=1e20,
max_trials=60)`) enforces the strong Wolfe conditions by step doubling and
bisection, without interpolation. It can also be used directly with
`EvaluationState.evaluate_trial` / `accept_trial` / `reject_trial`.

Stopping: gradient infinity norm `<= gradient_tolerance` (checked first);
relative decrease `<= function_tolerance` when that is positive; iteration and
evaluation limits are hard caps checked before each call.

`Status` codes: `ready`, `converged_gradient`, `converged_function`,
`iteration_limit`, `evaluation_limit`, `cancelled`, `invalid_input`,
`nonfinite`, `callback_error`, `line_search_failed`, `invalid_state`,
`non_descent`. `ready` does not mean converged. A raising callback becomes
`callback_error` with the text in `state.error_message`, and the previous
accepted point is kept.

This L-BFGS is not SciPy's or LBFGS++'s algorithm: stopping norms, line search
and budgets differ, so iteration counts and trajectories differ even when the
solution agrees. Use `LBFGSB` when an estimator must reproduce
`scipy.optimize.minimize(method="L-BFGS-B")`.

## L-BFGS-B

A statement-level port of the L-BFGS-B 3.0 C code in SciPy 1.18.1, driven the
way `scipy.optimize.minimize(fun, x0, method="L-BFGS-B", jac=True, bounds=...)`
drives it.

```mojo
var solver = LBFGSB[DType.float64](n, LBFGSBConfig())    # SciPy defaults
var status = solver.minimize(objective, initial, lower, upper)
print(solver.message(), solver.state.iterations, solver.state.evaluations)
```

| Item | Meaning |
| --- | --- |
| `LBFGSBConfig(history_size=10, max_iterations=15000, max_evaluations=15000, function_tolerance=2.220446049250313e-09, projected_gradient_tolerance=1e-5, max_line_search_steps=20, propagate_nonfinite=False)` | SciPy `maxcor`, `maxiter`, `maxfun`, `ftol`, `gtol`, `maxls` |
| `minimize(objective, initial, lower, upper) raises -> Int` | Bounds are rank-one arrays; use `-inf`/`+inf` for none. Raises for bad shapes, nonfinite start, NaN bounds, `lower > upper` |
| `state.x`, `state.gradient`, `state.value` | SciPy `res.x`, `res.jac`, and `f(res.x)` |
| `state.iterations`, `state.evaluations` | SciPy `nit`, `nfev` (= `njev`) |
| `converged()`, `scipy_warnflag()`, `message()` | Success flag, SciPy `res.status` (0/1/2), SciPy message text |
| `scipy_result_value` | SciPy's `res.fun`, which is the last evaluated value and differs from `state.value` after an abnormal line search |

Reproduced SciPy driver behavior: the start is clipped into the box; one
evaluation precedes the algorithm and a repeated point is served from a
one-point cache; iteration and evaluation limits are checked after each
iterate, so `max_evaluations` is a soft cap; all-fixed bounds give one
evaluation with `nit = 0`. Status and `nfev` match SciPy exactly; iterates
agree to rounding, because reference-BLAS loop order replaces OpenBLAS.

Differences: a raising callback stops with `callback_error` (SciPy propagates
the exception); with the default `propagate_nonfinite=False` a nonfinite
value or gradient stops with `nonfinite`. Set `propagate_nonfinite=True` for
objectives that signal infeasible trials with `+inf`, as scikit-learn's
Gaussian-process likelihood does. All arithmetic is Float64; Float32 rounds
only the published iterate, and has no SciPy trajectory guarantee.

## NNLS

`nnls(A, b, max_iterations=None) -> NNLSResult` solves
`argmin ||A x - b||_2` subject to `x >= 0`, translating SciPy 1.18.1's
Lawson-Hanson `nnls.c`. `A` is `(m, n)`, `b` is `(m,)` or `(m, 1)`; both may be
strided. The result has `x` (input dtype), Float64 `rnorm`, `iterations` and
`status`; `converged()` is false when the budget (default `3 * n`; `0` also
means the default) is exhausted.

Differences from SciPy: an exhausted budget returns `status == 3` with the
last feasible iterate instead of raising `RuntimeError`, so callers decide
whether to raise. Work is in Float64; Float32 results are rounded on output.
Nonfinite input and bad shapes raise `ValueError:`. There is no multi-column
right-hand side; call once per column, as scikit-learn does.
