# Bound-constrained L-BFGS-B

> Imported from the sibling `mojo-optimize` repository (local, no public remote),
> branch `feat/linear_model-nnls` at `e8c7a09`; `src/mojo_optimize/` is now
> `src/moxie/_optimize/`. Tests, fixtures and parity scripts are in `tests/_optimize/`
> ([validation](optimize-validation.md)). Paths to `tools/`, `docs/private/`,
> `benchmarks/`, `profiling/`, `tests/consumers/` and `tests/probes/` refer to
> the mojo-optimize checkout; those were not imported.

`LBFGSB[DType.float64]` (and `DType.float32`) minimizes a smooth objective
subject to `lower <= x <= upper`. It is a pure-Mojo, line-by-line port of the
L-BFGS-B 3.0 C translation shipped with **SciPy 1.18.1**
(`scipy/optimize/src/lbfgsb.c`, BSD-3-Clause; Byrd, Lu, Nocedal and Zhu 1995,
Morales and Nocedal 2011), driven exactly the way
`scipy.optimize.minimize(fun, x0, method="L-BFGS-B", jac=True, bounds=...)` drives
it. No foreign numerical code is called at run time.

```mojo
from moxie._optimize import LBFGSB, LBFGSBConfig, Objective, Status

var solver = LBFGSB[DType.float64](n, LBFGSBConfig())   # SciPy defaults
var status = solver.minimize(objective, initial, lower, upper)
if solver.state.has_accepted:
    var theta = solver.state.x.copy()
print(solver.message(), solver.state.iterations, solver.state.evaluations)
```

`objective` conforms to the existing [`Objective`](optimize-contracts.md) trait; its
callback contract (fill every gradient entry, do not retain buffers) is unchanged.
`initial`, `lower`, `upper` are rank-one NuMojo arrays of length `n` (strided
views are read correctly). Use `-inf` / `+inf` for a missing bound.

## API

| Item | Meaning |
| --- | --- |
| `LBFGSBConfig(history_size=10, max_iterations=15000, max_evaluations=15000, function_tolerance=2.2204460492503131e-09, projected_gradient_tolerance=1e-5, max_line_search_steps=20, propagate_nonfinite=False)` | SciPy `maxcor`, `maxiter`, `maxfun`, `ftol`, `gtol`, `maxls`; `validate()` raises on invalid values |
| `LBFGSB[dtype](n, config)` | Allocates the reusable workspace; raises for `n <= 0` (SciPy: `ERROR: N .LE. 0`) or invalid config |
| `minimize(objective, initial, lower, upper) raises -> Int` | Runs one solve, returns the `Status`; raises only for invalid shapes, nonfinite start, NaN bounds, `lower > upper` or an empty side (`lower=+inf` / `upper=-inf`) |
| `state.x`, `state.gradient`, `state.value` | Point SciPy returns as `res.x` / `res.jac`, and `f(state.x)` |
| `state.has_accepted` | False only when the very first evaluation failed |
| `state.iterations`, `state.evaluations` | SciPy `nit`, `nfev` (= `njev`) |
| `state.task_message` | Reference message code (401, 402, 502, 504, 0) |
| `converged()`, `scipy_warnflag()`, `message()` | Convergence flag, SciPy `res.status` (0/1/2) and message text |
| `scipy_result_value` | SciPy's `res.fun`: the value of the **last evaluation**; equals `state.value` except after an abnormal line search (see below) |
| Diagnostics | `bfgs_updates`, `skipped_updates`, `restarts`, `cauchy_segments`, `line_search_steps`, `free_variables`, `active_constraints`, `projected_gradient_norm`, `last_step`, `direction_norm`, `directional_derivative`, `line_search_info`, `subspace_word`, `projected_start`, `all_fixed` |

## Statuses and messages

| Status | `message()` | SciPy `status` |
| --- | --- | --- |
| `converged_gradient` | `CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL` (or `All independent variables were fixed by bounds.`) | 0 |
| `converged_function` | `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH` | 0 |
| `iteration_limit` | `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT` | 1 |
| `evaluation_limit` | `STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT` | 1 |
| `line_search_failed` | `ABNORMAL: ` (SciPy's exact text) | 2 |
| `callback_error` | `CALLBACK ERROR: <text>` (SciPy would propagate the exception) | 2 |
| `nonfinite` | `NONFINITE: ...` (only with `propagate_nonfinite=False`) | 2 |

## Driver semantics reproduced from SciPy

- The start is clipped (`np.clip`) into the box before the first evaluation.
- One evaluation happens before the algorithm starts (ScalarFunction); a request
  at exactly the last evaluated point is served from a one-point cache and is
  not counted, so `evaluations` equals SciPy's `nfev`.
- After every accepted iterate, `iterations += 1`; the run stops with
  `iteration_limit` when `iterations >= max_iterations`, else with
  `evaluation_limit` when `evaluations > max_evaluations`. These are checked
  before the convergence tests of that iterate, exactly as in SciPy. Therefore at
  least one iteration always happens, and `max_evaluations` is a soft cap.
- When every variable has `lower == upper`, SciPy's `minimize` does not call the
  solver: one evaluation at the bounds, `nit = 0`, success. This is reproduced.
- Stopping: projected-gradient infinity norm `<= gtol`, or
  `(f_k - f_{k+1}) / max(|f_k|, |f_{k+1}|, 1) <= ftol` (the reference's
  `factr*epsmch` with `factr = ftol/eps`).
- Abnormal line search: after `max_line_search_steps` trials, or a non-descent
  direction, the reference restores the start of the line search. With stored
  corrections it discards them and restarts from steepest descent (`restarts`);
  without, it stops with `line_search_failed`. SciPy then reports `res.x` = the
  restored point but `res.fun` = the last trial's value (its wrapper holds a stale
  `f`). `state.value` is the correct `f(state.x)`; `scipy_result_value` is SciPy's
  value, for consumers (e.g. sklearn's GP restart selection) that need it.

## Nonfinite values and callback errors

With the default `propagate_nonfinite=False` a NaN/infinite value or gradient
stops the run with `nonfinite`; the last accepted iterate is kept. With `True`
the values flow into the algorithm exactly as in SciPy, which is required for
objectives that signal an infeasible trial with `+inf` (for example sklearn's
Gaussian-process likelihood returns `+inf` when a Cholesky factorization fails;
Moré–Thuente then backtracks). A raising callback stops with `callback_error`
and restores the last accepted iterate (SciPy would propagate the exception).

## Algorithm

Per iteration: generalized Cauchy point along the projected steepest-descent
path using the compact representation `B = theta*I - W M W'` (`cauchy`, `bmv`,
breakpoints ordered with the reference heap `hpsolb`); free/active set
bookkeeping (`freev`); subspace minimization over the free variables using the
factored 2m x 2m matrix K (`formk`, `cmprlb`, `subsm` with the 3.0 projection
and backtracking); Moré–Thuente line search `dcsrch`/`dcstep` with
`ftol=1e-3, gtol=0.9, xtol=0.1`, a maximum step to the box boundary and an
initial step `min(1/||d||, stpmx)` on the first iteration of a not-fully-boxed
problem; limited-memory update (`matupd`, `formt`) skipped when
`s'y <= eps * (-g's)`. Factorization failures reset the memory exactly like the
reference.

BLAS/LAPACK calls of the reference are replaced by loops in reference-BLAS order
(ascending dot products, descending back substitution, unblocked `dpotf2`
Cholesky with reciprocal scaling). SciPy links OpenBLAS, whose kernels round
differently in the last bit; trajectories therefore agree to rounding, not
bitwise (see parity below).

## Precision and workspace

All algorithm arithmetic is Float64 for both dtypes. For `DType.float32` the
iterate is rounded to Float32 only for the callback and the published state;
the Float32 path is tested for correctness but has no SciPy trajectory claim.

Persistent workspace, allocated once per solver and reused by every `minimize`:
Float64 `(2m + 11) n + 11 m^2 + 10 m` elements (secant matrices, middle
matrices, 9 n-vectors and the evaluation cache), `4 n` integers, and `4 n`
elements of the problem dtype (published state and callback buffers). SciPy's
core uses `2mn + 5n + 11m^2 + 8m` doubles and `3n` integers. Error text may
allocate.

## Evidence

`pixi run test _optimize` runs `tests/_optimize/lbfgsb_edges.mojo` (validation, statuses, callback
failures, nonfinite policies, budgets, all-fixed, workspace reuse, Float32) and
both isolated consumers. `pixi run parity optimize` additionally runs
`tests/_optimize/lbfgsb_parity.py` over 23 persisted fixtures (`tests/_optimize/fixtures/lbfgsb.json`,
regenerated by `tools/lbfgsb_fixtures.py`): coupled quadratics with interior and
active solutions, fixed coordinates, starts outside the box, mixed infinite
bounds, a 1e-9 interval, badly scaled gradients (1e-4..1e6), rank-deficient
quadratics, bounded/unbounded Rosenbrock (n up to 10, history eviction with
m=3), all-fixed, a dense n=20 problem, iteration/evaluation limits, line-search
failure and repeated restarts, an `+inf` barrier and an inconsistent gradient.
Each fixture runs through the native driver, the pinned SciPy C core with a
C++ driver reproducing the Python wrapper, and installed SciPy 1.18.1. The
compiled core must reproduce SciPy exactly; the native solver must match status,
message, `nit` and `nfev` exactly, all evaluated points/values to 1e-9 relative
(1e-7 for two 60-90 iteration ill-conditioned Rosenbrock runs where the OpenBLAS
rounding difference grows smoothly from 1e-16), feasibility and the projected
gradient KKT residual.

Timing (pyperf, AMD Ryzen 9 5950X shared with other jobs, complete bounded
solves of a boxed diagonal quadratic, 11 iterations): native 98 us vs SciPy core
36 us at n=32; 9.4 ms vs 2.0 ms at n=4096. The native kernels are unoptimized
scalar List loops (profile: `cauchy`, `subsm`, `formk`, the driver's O(n)
loops); for the intended small-n consumers (GP hyperparameters) the objective
dominates. Raw data: `benchmarks/lbfgsb-*.json`, `profiling/lbfgsb-n4096-perf.txt`.
