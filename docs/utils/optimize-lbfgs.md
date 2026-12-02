# Unconstrained L-BFGS

> Imported from the sibling `mojo-optimize` repository (local, no public remote),
> branch `feat/linear_model-nnls` at `e8c7a09`; `src/mojo_optimize/` is now
> `src/moxie/_optimize/`. Tests, fixtures and parity scripts are in `tests/_optimize/`
> ([validation](optimize-validation.md)). Paths to `tools/`, `docs/private/`,
> `benchmarks/`, `profiling/`, `tests/consumers/` and `tests/probes/` refer to
> the mojo-optimize checkout; those were not imported.

`LBFGS[DType.float32]` and `LBFGS[DType.float64]` implement a pure-Mojo CPU
limited-memory BFGS solver. Storage is the pinned, unmodified NuMojo NDArray.
There is no C/C++/Fortran/Python optimizer call in this package.

```mojo
from moxie._optimize import LBFGS, Config, Status

# objective conforms to Objective; initial is a rank-one NuMojo NDArray.
var solver = LBFGS[DType.float64](
    initial.size,
    Config(history_size=10, gradient_tolerance=1e-8),
)
var status = solver.minimize(objective, initial)
if solver.state.has_accepted:
    var solution = solver.state.x.copy()
```

The full runnable consumers are `tests/consumers/a/main.mojo` (Float32 quadratic)
and `tests/consumers/b/main.mojo` (Float64 Rosenbrock). They compile independently
with copies of the same library and dependency sources. `initial` is borrowed
and copied; accepted results belong to the solver. Treat public state/configuration
fields as read-only; use `copy()` for a snapshot surviving another solve.

For iteration observation or cancellation between steps:

```mojo
if solver.initialize(objective, initial):
    while solver.state.status == Status.ready:
        if not solver.step(objective):
            break
        # solver.state is the newly accepted point, including a final point.
```

Pass `cancelled=True` to `initialize`, `minimize`, or `step` to stop before that
operation's objective calls. This synchronous API does not interrupt a callback.
Callback exceptions preserve the previous accepted point and become
`Status.callback_error`; the text is in `state.error_message`.

## Implemented variant

The implementation uses scaled inverse-BFGS two-loop recursion, FIFO secant-pair
storage, cautious curvature skips, and a strong-Wolfe bracketing/zoom search with
bisection. The formulation was checked against the pinned libLBFGS and LBFGS++
sources; this is not an exact behavioral port of either library.

For each accepted step, store `s = x_new - x_old` and `y = g_new - g_old`.
Keep at most `m = history_size` pairs in a circular buffer. Compute
`sy = dot(s,y)`, `yy = dot(y,y)`, and `ss = dot(s,s)` with Float64 accumulation.
An update is skipped, without eviction, if these are nonfinite, `ss`/`yy` is zero,
`sy <= epsilon(dtype)*sqrt(ss)*sqrt(yy)`, or the reciprocal/scaling is not finite
and positive. This covers zero, negative, almost-orthogonal, and unrepresentably
small curvature. Otherwise the initial inverse-Hessian scale is `sy/yy`.

Apply the retained pairs newest-to-oldest, scale by `sy/yy`, then apply corrections
oldest-to-newest. With no history the direction is `-gradient`. If a history-based
direction is nonfinite or lacks a finite negative directional derivative, clear
the history and retry steepest descent. If that also cannot produce a finite
negative slope, report `non_descent`. Arithmetic underflow/overflow can cause this
status even when the mathematical direction is descending.

The first search starts at `min(1, 1/||gradient||_inf)`; later searches start at 1.
There is no dense Hessian allocation, linear solve, or factorization dependency.

## Line search

`LineSearch` is independently usable with `EvaluationState` and a contiguous
finite direction. `search()` leaves a pending trial on success; it does not commit.
Call `state.accept_trial()` or `state.reject_trial()` afterwards. Its workspace
must have the same dimension as the state. Defaults in `LineSearchConfig`:

| Setting | Default |
| --- | ---: |
| Armijo coefficient `c1` | 1e-4 |
| Strong-Wolfe coefficient `c2` | 0.9 |
| Minimum step | 1e-20 |
| Maximum step | 1e20 |
| Maximum proposed trials | 60 |

A trial must satisfy sufficient decrease and
`abs(dot(g_trial,d)) <= -c2*dot(g_initial,d)`. The search doubles unbracketed steps,
then bisects a bracket. It does not use polynomial interpolation. A finite trial
that decreases the objective but fails the curvature condition is not accepted
merely because the search budget has expired.

Nonfinite candidate coordinates are rejected before calling the objective.
Nonfinite returned values/gradients and overflowed directional slopes shrink the
bracket. Callback errors and exhausted evaluation/iteration budgets terminate the
search. Unbracketed steps that round back to the starting point are expanded;
a bracket that cannot make representable progress fails explicitly. Every proposed
point consumes a line-search trial, including points that require no callback.
`last_step` is zero on failure; `trials` includes attempted proposals. Successful
searches expose `initial_slope` and `final_slope` for verification.

Failure discards pending trial validity and preserves the last accepted vector,
objective, gradient and iteration count. The function/gradient evaluation counts
still include rejected callback attempts. Search exhaustion returns
`line_search_failed`; an evaluation cap remains `evaluation_limit`.

## Stopping, budgets, and diagnostics

- Gradient convergence uses the absolute infinity norm and `gradient_tolerance`.
- Function convergence is enabled only when `function_tolerance > 0` and uses
  `(f_old - f_new) / max(1, abs(f_old), abs(f_new)) <= function_tolerance`.
- Gradient convergence takes priority at initialization and after each accepted
  step. If neither test passes, the next step checks the iteration budget.
- Zero evaluations forbids initialization. Zero iterations allows the initial
  evaluation but no search. Budgets are hard caps, unlike SciPy's wrapper checks
  after complete line searches. Already-stationary initial points converge with
  zero accepted steps.
- `history_updates`, `skipped_updates`, and `direction_resets` expose numerical
  decisions. Reinitializing a solver clears history and counters while retaining
  its allocated workspace.

An objective supplies matching value and gradient together; both evaluation
counters count the same actual callback attempts. See [CONTRACTS.md](optimize-contracts.md)
for ownership and callback preconditions. Bounds are unsupported: this API has no
bounds argument. Bound-constrained problems use the separate
[L-BFGS-B](optimize-lbfgsb.md) solver.

## Evidence and performance scope

`pixi run parity optimize` compiles all modules, tests both dtypes and isolated consumers,
validates native trace rows and strong-Wolfe inequalities, and runs locally built
SciPy L-BFGS-B and LBFGS++ L-BFGS comparisons. Four persisted solver fixtures cover
quadratic, Rosenbrock, a diagonal quadratic with condition number 10,000, and a
coupled quadratic. Edge tests cover flat/linear objectives, tiny/large objective
scales, nonfinite callbacks, errors, cancellation, caps, invalid configuration,
non-descent directions, recovery, curvature skips, eviction and reuse. An
independent explicit dense inverse-BFGS oracle checks nonorthogonal history pairs
and eviction in both precisions.

Native stopping uses infinity norm; LBFGS++ uses Euclidean norm. Search rules also
differ: its pinned Nocedal-Wright search interpolates and can return a decreasing
step without strong Wolfe on exhaustion. Native search fails in that situation.
The SciPy comparison is a different algorithm, not an alias. Matching final
solutions is supplemented by traces; no exact sklearn/SciPy trajectory claim is made.

Persistent numerical workspace is `dtype_size*(6*n + 2*m*n) + 16*m` bytes, excluding
NuMojo metadata, scalar fields, callback storage, allocator overhead and error text.
The six vectors are accepted/trial points and gradients, direction and candidate.
Secant pairs use the problem dtype; history denominators/coefficients use Float64.
The numerical step code reuses buffers; allocation behavior is also inspected with
native timing/profiling tools. No general-purpose array implementation was added.

`tests/probes/vector_primitives.mojo` compares a scalar dot product with NuMojo's
`sum(a*b)` before selecting the allocation-free path. The eager expression creates
a temporary and was slower on the tested sizes. The probe covers 1, 32, 4096 and
262144 elements in both dtypes; raw timings are in `benchmarks/vector-primitives.csv`.
These brief measurements guide the first implementation, not a portable speed claim.

Run `pixi run benchmark-build`, then:

```sh
pixi run python tools/benchmark_lbfgs.py --size 32 --processes 1 --values 3 \
  --warmups 1 --min-time 0.01 -o benchmarks/lbfgs-n32.json
```

Use `--size 32768` for a larger history workload. pyperf measures native timed
regions for workspace setup/destruction, objective evaluation, history update,
two-loop direction and a complete solve reusing workspace. Process startup and
fixture construction are excluded. Setup covers each implementation's own reserved
buffers; LBFGS++ may allocate further line-search temporaries during a solve.
Both use identical diagonal inputs, but norm-based stopping and evaluation counts
can differ, so whole-solve timings are not per-iteration kernel ratios. Short runs
can emit stability warnings. These are conservative baseline builds; host-specific
SIMD optimization is deferred. Raw data remains under `benchmarks/` and `profiling/`.

### Initial timing results

Final-source pyperf runs on this AMD Ryzen 9 5950X host used one worker process,
three measured values and one warmup. Some runs reported instability; these means
are an initial baseline, not a precise speed guarantee. Times below are microseconds.

| Timed operation | Mojo, n=32 | LBFGS++, n=32 | Mojo, n=32768 | LBFGS++, n=32768 |
| --- | ---: | ---: | ---: | ---: |
| Workspace setup/destruction | 1.41 | 0.115 | 42.8 | 19.5 |
| Objective and gradient | 0.0322 | 0.0256 | 25.9 | 23.2 |
| History update | 0.0829 | 0.0287 | 103 | 21.3 |
| Two-loop direction, 10 pairs | 0.695 | 0.370 | 697 | 268 |
| Complete solve, reused workspace | 9.15 | 5.12 | 11900 | 10500 |

The native update includes curvature validation that the reference's direct
`add_correction` benchmark does not perform. A separate seven-start sample recorded
84 accepted steps / 91 evaluations for native n=32 versus 100 / 107 for LBFGS++;
at n=32768 the totals were 98 / 105 versus 119 / 154. Different stopping norms and
line searches explain why solve timing should not be read as equal work per run.
Raw final-source files are `benchmarks/lbfgs-final-n32.json`,
`benchmarks/lbfgs-final-n32768.json`, and `benchmarks/solve-counters.json`.

Memcheck on the numerical edge tests reported zero errors and no definitely,
indirectly or possibly lost bytes. Seven runtime blocks remained reachable.
Reproduce with `DEBUGINFOD_URLS=https://debuginfod.archlinux.org pixi run memory`
after building; logs remain in `profiling/`. This check covers the exercised paths.
