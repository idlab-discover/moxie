# Nonnegative least squares

> Imported from the sibling `mojo-optimize` repository (local, no public remote),
> branch `feat/linear_model-nnls` at `e8c7a09`; `src/mojo_optimize/` is now
> `src/moxie/_optimize/`. Tests, fixtures and parity scripts are in `tests/_optimize/`
> ([validation](optimize-validation.md)). Paths to `tools/`, `docs/private/`,
> `benchmarks/`, `profiling/`, `tests/consumers/` and `tests/probes/` refer to
> the mojo-optimize checkout; those were not imported.

`nnls(A, b, max_iterations=None)` solves `argmin_x ||A x - b||_2` subject to
`x >= 0` and returns `NNLSResult[dtype]` with owned `x` (input dtype), Float64
`rnorm = ||A x - b||_2`, `iterations` (inner active-set passes) and `status`.

```mojo
from moxie._optimize import nnls
var result = nnls(A, b)          # A: (m, n) NDArray, b: (m,) or (m, 1)
if not result.converged():       # status 3: iteration budget exhausted
    raise Error("RuntimeError: Maximum number of iterations reached.")
```

## Algorithm and provenance

A statement-level translation of SciPy 1.18.1 `scipy/optimize/src/nnls.c`
(BSD-3-Clause), the C port of the Lawson-Hanson active-set algorithm
(*Solving Least Squares Problems*, SIAM 1995, chapter 23). Column selection by
the largest dual coefficient, the Householder reflector (LAPACK DLARFGP, with
nonnegative diagonal) and its application (DLARF), the linear-dependence test
`|pivot| > 100 * spacing(||A[:indz, j]||)`, Givens re-triangularization (DLARTGP)
when coefficients leave the passive set, and the SciPy iteration counter and
`3 * n` default budget are reproduced. `max_iterations=0` means the default, as
SciPy's `if not maxiter`. The SciPy wrapper's `n == 0` early return (empty x,
`||b||`) is reproduced. One deliberate difference: if the passive set ever
becomes empty inside the removal loop (unreachable in exact arithmetic; the C
code would read `indices[-1]`), the removal loop stops instead.

## Storage, dtype and failures

A and b may be strided NuMojo views and are never modified. The solver copies A
into an internal Float64 column-major workspace (m*n) plus m+n+n+m Float64 and
n integer scratch; SciPy also casts to float64. Float32 inputs are solved in
Float64 and rounded on output. Nonfinite inputs and invalid shapes raise
`Error` with a `ValueError:` prefix. An exhausted budget returns `status == 3`
with the last feasible iterate (SciPy raises `RuntimeError`; consumers decide).
There is no warm start, no bounds other than zero lower bounds, and no sparse
or multi-right-hand-side API (call once per column, as sklearn does).

## Validation

- `tests/_optimize/nnls.mojo` (`pixi run test _optimize`): SciPy docstring examples, all-negative b,
  active constraints, strided views vs materialized copies (identical results and
  pass counts), empty/zero/rank-deficient designs, invalid shapes/NaN/budgets,
  input preservation, Float32 and Float64.
- `tests/_optimize/nnls_parity.py` (`pixi run parity optimize`): 16 deterministic problems (tall,
  wide, square, positive design with many active constraints, 1e6/1e-6 scaling,
  duplicate/zero columns, documented cases) against SciPy's `__nnls` compiled
  locally with OpenBLAS/LAPACK. Float64 status and pass counts match exactly;
  x and rnorm agree within 1e-9 relative (observed max 3.4e-15, summation order
  of dot/norm kernels differs). Float32 inputs agree with the Float64 reference
  on the same rounded data within 5e-5 relative (observed 3.3e-8).
