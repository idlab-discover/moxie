# Objective and accepted-state contract

> Imported from the sibling `mojo-optimize` repository (local, no public remote),
> branch `feat/linear_model-nnls` at `e8c7a09`; `src/mojo_optimize/` is now
> `src/moxie/_optimize/`. Tests, fixtures and parity scripts are in `tests/_optimize/`
> ([validation](optimize-validation.md)). Paths to `tools/`, `docs/private/`,
> `benchmarks/`, `profiling/`, `tests/consumers/` and `tests/probes/` refer to
> the mojo-optimize checkout; those were not imported.

This boundary evaluates objectives and preserves accepted state.
[LBFGS](optimize-lbfgs.md) supplies step selection and convergence checks on top of it.
Import `Config`, `Objective`, `EvaluationState`, and `Status` from `moxie._optimize`.

## Objective boundary

An objective conforms to `Objective`, supplies the associated `dtype` (`DType.float32`
or `DType.float64`), and implements:

```mojo
def evaluate(mut self, x: NDArray[Self.dtype],
             mut gradient: NDArray[Self.dtype]) raises -> SIMD[Self.dtype, 1]
```

Return the scalar objective and fill every gradient entry. Inputs and outputs
are rank-one contiguous NuMojo NDArrays of the same positive dimension and dtype.
Objective-specific data belongs to the objective. There are no estimator imports,
Python calls, foreign math calls, parameter packing, or loss policies in the library.

The callback must not mutate `x`, replace/resize either array, retain a view or
pointer into either buffer, or mutate the evaluation state. These are API
preconditions; NuMojo shared views do not enforce deep immutability. Callback
state, such as a counter or reusable model workspace, may be mutated. Callbacks
must be synchronous. There is no concurrent cancellation or thread-safety promise.

## Storage and ownership

`EvaluationState[dtype](n, Config(...))` owns independent accepted `x` and
`gradient` and separate trial `x` and `gradient`. Constructor validation rejects
zero/negative dimension and invalid configuration with an error. State is movable,
not copyable. Its fields are read-only to callers by contract; do not alter
configuration or buffer metadata after construction. Only the documented methods
may change state. In particular, a caller needing a retained result uses
`state.x.copy()` and checks `has_accepted` first.

External candidate arrays can be rank-one strided views, including nonzero
offsets. Metadata and backing extents must be valid NuMojo metadata; this API
cannot make a forged unsafe view safe. Candidates must have exactly `n` finite
values. They are copied to contiguous trial storage before callback invocation.
Accepted data is copied only on commit. Trial buffers are reused, and acceptance
never aliases the caller's input. There is no general-purpose array wrapper.

Persistent numerical workspace in this stage is `4*n*sizeof(dtype)` plus NuMojo
metadata and state scalars; error text may allocate. Allocation failure propagates
from construction. This is a storage count, not measured allocator overhead.
`history_size` is validated here; the LBFGS wrapper allocates bounded `s`/`y`
history of `2*m*n` scalars plus scratch once per workspace, with explicit eviction.
See the solver documentation for its full workspace accounting.

## Operations and failures

- `initialize(objective, initial, cancelled=False)` starts a new run, clears counts
  and validity, and evaluates the initial point. A successful initial evaluation
  is accepted with zero iterations. A failed initialization has no accepted result,
  even if this state held a result from an earlier run.
- `evaluate_trial(objective, candidate, cancelled=False)` requires a valid accepted
  state and `Status.ready`. It invalidates any previous pending trial. It never
  changes accepted `x`, gradient, or value. Success means a finite trial exists,
  not that an algorithm has accepted or converged on it.
- `accept_trial(cancelled=False)` commits a valid pending trial and increments the
  accepted-step count. Double acceptance or acceptance without a trial fails with
  `invalid_state`. Cancellation discards the trial and preserves accepted state.
- `reject_trial()` discards a pending trial. A nonfinite trial can be rejected to
  restore `ready` when there is an accepted point, allowing a future line search
  to try a smaller step. Other failures remain terminal until `initialize`.

`evaluations`, `function_evaluations()`, and `gradient_evaluations()` count actual
combined callback attempts, including callbacks that raise or return nonfinite
values. They are equal because the interface always requests value and gradient
together. Input validation, cancellation, and exhausted budgets do not call the
objective. Gradient buffers are filled with NaN before each call to detect missing
writes. Exceptions become `callback_error` with `error_message`; nonfinite returned
values or gradients become `nonfinite`. Failure never commits a trial.

`max_evaluations=0` forbids even the initial call. `max_iterations=0` permits the
initial call but forbids trials. Limits are hard caps checked before the call;
this is a deliberate contract and is not a claim of SciPy budget compatibility.
Cancellation is checked before objective evaluation and again at acceptance when
requested by the caller. It cannot interrupt an executing objective.

Statuses currently produced: `ready`, `iteration_limit`, `evaluation_limit`,
`cancelled`, `invalid_input`, `nonfinite`, `callback_error`, `invalid_state`.
`converged_gradient`, `converged_function`, and `line_search_failed` are reserved
for algorithms and are emitted by LBFGS, not by this evaluation boundary.
LBFGS/LineSearch also emit `non_descent` when no finite negative slope exists. `ready` is not a success/convergence
claim. Tolerances must be finite and nonnegative. History capacity must be positive.

## Vector operations and algorithm stages

The boundary reuses stdlib `isfinite`/`nan` and NuMojo allocation, copy, views,
and origin-tracked pointers. Access to the pinned stride buffer is isolated to
the two boundary helpers, after rank validation. No factorization dependency is
required. Candidate metadata must be valid; forged unsafe views remain outside
the API contract.

L-BFGS uses contiguous vectors internally and allocation-free scalar loops, with
Float64 accumulation for dot products. The selected implementation and the
NuMojo comparison probe are documented in [LBFGS.md](optimize-lbfgs.md).

The implementation/test matrix for unconstrained L-BFGS is in
mojo-optimize's `docs/prompts/01-lbfgs.md`. Bound-constrained L-BFGS-B ([LBFGSB.md](optimize-lbfgsb.md)) reuses the `Objective`
callback and `Status` codes but owns its own state type (`LBFGSBState`) with
SciPy's evaluation-cache and soft-budget semantics instead of `EvaluationState`.
