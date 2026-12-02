# Numerical policy

Learning and prediction run in pure Mojo. Python, scikit-learn, NumPy and
SciPy are reference and validation tools only (the notebooks use them for
I/O and comparison). This page fixes which libraries numerical code uses and
the storage, dtype and reduction rules shared by all families.

## Which library to use

In order of preference:

1. **Numax** CPU kernels where they fit the contract. Numax arrays and tensors
   are separate from NuMojo storage and several entry points need
   compile-time shapes, so current use is targeted: compensated summation
   (`numax.core.compensated`), `erfinv`, and the optional decomposition
   backend `moxie_numax`.
2. **Mojo stdlib, NuMojo and MAX primitives**: `std.math`, `std.random`
   (Philox only for streams that need no NumPy compatibility), NuMojo
   creation, copies, views, elementwise operations and rank-2 matrix products.
3. **Vendored solvers** when neither meets the contract:
   [`moxie._linalg`](linalg.md) (factorizations, least squares, eigen, FFT,
   Krylov) and [`moxie._optimize`](optimize.md) (L-BFGS, L-BFGS-B, NNLS).
4. **Minimal custom kernels** in their shared owner (`moxie.utils.extmath`,
   `moxie.utils._libm`, `moxie._special`) or inside the family, when a library
   operation is wrong for the contract, allocates a matrix-sized temporary, or
   needs a conversion copy per call.

Any other numerical runtime dependency requires a project decision. Prefer a
direct library call, then a bounded-memory composition, then a custom kernel.

## Dense storage

- Use `numojo.NDArray[DType.float32]` or `NDArray[DType.float64]` directly,
  with `numojo.Shape` and `numojo.Item`. Samples are rows, features columns.
  Do not introduce a replacement array container.
- Dtype is a compile-time parameter. There is no runtime promotion; Float32
  inputs produce Float32 results unless an estimator documents otherwise.
- Borrow inputs for computation. Use `.copy()` for fitted snapshots; never
  retain a mutable alias to caller data as learned state.
- `.view()` shares storage and keeps the buffer alive. Slicing, `.reshape()`,
  `.T()` and `.astype[...]()` allocate copies; do not treat them as free views.
  A strided view is `.view_with_layout(shape, strides, offset)` with strides in
  **elements**. Copying a strided view copies its backing buffer.
- Read strided inputs through their strides (negative strides and nonzero
  offsets are valid). Concurrent mutation and overlapping in-place operations
  are not supported.

## NuMojo operations

| Operation | Status |
| --- | --- |
| Creation, deep copy, explicit views | Use |
| Elementwise multiply, column-broadcast subtraction | Use for finite matrices |
| Rank-2 `@` (Gram and rectangular products) | Use; correctness baseline, slower than NumPy on large inputs |
| Global `numojo.sum` | Use for finite data; accumulates in the input dtype |
| `numojo.mean` | Pass `returned_dtype=dtype` to keep the dtype; the sum still accumulates in the input dtype |
| `numojo.sum(A, axis)` | Do not use: 1-D axis use raises and a singleton output can terminate the process. Use `extmath.sum_axis2d` |
| Vector `@` vector | Returns a `(1, 1)` matrix, not a scalar; batched broadcasting is not supported |
| `numojo.dot` | Not used (reduces vectors to a 0-D scalar since 0.12) |
| `solve`, `inv`, unpivoted LU | Do not use: a nonsingular zero-pivot case produces NaN. Use `moxie._linalg` |
| Variance with `ddof` | Do not use: validates `ddof` against unrelated dimensions |
| NuMojo random sampling | Do not use for `random_state`: it reseeds internally. Use `moxie.utils._random` |
| Sparse, QR, SVD, Cholesky, eigen, least squares | Not in NuMojo; use `moxie._linalg` |

## Reductions and dtypes (`moxie.utils.extmath`)

- `sum_axis2d[dtype](x, axis)`: matrix-only axis sum (axis -2 to 1), Float64
  accumulation, input-dtype output, empty reduced dimensions allowed.
- `row_squared_norms[dtype](x)`: squared row norms without a matrix-sized
  intermediate, Float64 accumulation, input-dtype output.

Both accept Float32/Float64 only, read any strides, allocate only the result
and raise `ValueError:` on invalid rank or axis. Widening Float32 accumulation
to Float64 is a deliberate difference from NumPy: low bits can differ.
`row_squared_norms` is not sklearn's `row_norms` (no unsquared or sparse
variant).

General rules for reductions:

- State the accumulation dtype. Widen Float32 to Float64 where the reference
  algorithm's accuracy depends on it; otherwise follow the reference.
- Preserve the reference reduction order when an estimator's output is
  compared bit-for-bit or a tie-break depends on it (for example legacy RNG
  arithmetic, NNLS, L-BFGS-B, which replicate reference-BLAS order).
- NaN and infinity propagate through kernels; each estimator applies its own
  finite-input rule and raises `ValueError:` for rejected input.
- Builds use `--fp-mode=contract=off`. Fused multiply-add contraction changes
  rounding and breaks NumPy-compatible RNG and rejection decisions.

## Scalar transcendental functions

On Mojo 1.2.0, `std.math.exp` (up to 3e-10 relative error, wrong for
subnormal results) and `pow` (up to 2e-10 relative) are not libm-accurate.
`moxie.utils._libm` is the one module that fixes this:

| Function | Use |
| --- | --- |
| `log`, `log1p`, `log10`, `expm1` (1 ulp), `erf` (2 ulp) | `std.math` directly |
| `exp` | `moxie.utils._libm.exp` (Float32/Float64 SIMD, via `llvm.exp` to the platform libm) |
| `pow`, `**` on Float64 | `moxie.utils._libm.pow_float64` (via `llvm.pow`) |
| `erfc`, `lgamma` | Avoid in accuracy-sensitive code (`erfc` loses accuracy in the tail; `lgamma` is 200 ulp near 2). `moxie._special.gammaln` uses `lgamma` where its accuracy suffices |

Platform libm (glibc) is preferred over Numax's `exp` because it matches
NumPy on the same platform and was correctly rounded far more often in
comparison. Do not compose `pow` from `log` and `exp`: it amplifies rounding
and mishandles negative bases and signed zero. A few modules still call
`llvm.pow` or `llvm.log` inline; they compute the same libm result.

## SIMD and parallelism

Enable SIMD or parallel loops only where the estimator's contract permits a
different reduction order and a measurement supports the change. Kernels that
replicate a reference order stay scalar.

## Shared numerical owners

| Area | Module | Document |
| --- | --- | --- |
| Dense reductions | `moxie.utils.extmath` | this page |
| Scalar libm | `moxie.utils._libm` | this page |
| Linear algebra | `moxie._linalg` | [linalg.md](linalg.md) |
| Optimization | `moxie._optimize` | [optimize.md](optimize.md) |
| Special functions | `moxie._special` | [shared-surface.md](shared-surface.md#special-functions-moxie_special) |
| Random state | `moxie.utils._random` | [shared-surface.md](shared-surface.md#random-state-moxieutils_random) |
| Labels | `moxie.utils.multiclass` | [shared-surface.md](shared-surface.md#labels-moxieutilsmulticlass) |

Sparse storage is not available in these owners. Families document any
sparse support they implement themselves.
