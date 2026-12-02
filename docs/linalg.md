# Dense linear algebra (`moxie._linalg`)

Private CPU linear algebra on NuMojo `NDArray[DType.float32]` and
`NDArray[DType.float64]`, in pure Mojo with no BLAS/LAPACK. Vendored from
mojo-linalg; notices for translated code are in
[../LICENSES/LAPACK.txt](../LICENSES/LAPACK.txt),
[../LICENSES/SciPy.txt](../LICENSES/SciPy.txt) and
[../LICENSES/scikit-learn.txt](../LICENSES/scikit-learn.txt). Special functions live in
`moxie._special` ([shared-surface.md](shared-surface.md)). See
[numerics.md](numerics.md) for when to use this package.

```mojo
from numojo import Shape, zeros
from moxie._linalg import cholesky, triangular_solve

def main() raises:
    var a = zeros[DType.float64](Shape(1, 1))
    a.unsafe_set(0, 4)
    var b = zeros[DType.float64](Shape(1))
    b.unsafe_set(0, 6)
    var factor = cholesky(a)
    var x = factor.solve(b)                       # [1.5]
    var y = triangular_solve(factor.lower_factor(), b)   # [3]
```

## API

Options after the arrays are keyword-only. Factories return owned factor
structs whose accessors return independent copies.

| Call | Result |
| --- | --- |
| `cholesky(A, lower=True)` | `CholeskyFactor`: `lower_factor()`, `order()`, `solve(B)`, `solve_inplace(mut B)`, `slogdet()` |
| `triangular_solve(T, B, lower=True, transpose=False, unit_diagonal=False)` | Solution of op(T) X = B; `triangular_solve_inplace(T, mut B, ...)` overwrites B |
| `qr(A)` | `QRFactor`: column-pivoted Householder; `q()` (m,k), `r()` (k,n), `permutation()`, `rank(rtol=, atol=)`; `A[:, p] = Q R` |
| `svd(A, max_sweeps=100)` | `SVDFactor`: one-sided Jacobi; `u()`, `singular_values()` (descending), `vt()`, `sweeps`, `solve(B, rtol=, atol=)` |
| `least_squares(A, B, rtol=, atol=, max_sweeps=100)` | `LeastSquaresResult`: minimum-norm `solution`, `rank`, `cutoff` |
| `symmetric_eigh(A, lower=True, max_sweeps=100)` | `SymmetricEigenFactor`: ascending signed `eigenvalues()`, `eigenvectors()` (columns), `pseudoinverse(rtol=, atol=)` |
| `leading_symmetric_eigenpairs(A, count)` | `SymmetricEigenpairs`: `count` largest, descending `values` and column `vectors`; reads the lower triangle |
| `symmetric_pinv(A, rtol=, atol=, lower=True, max_sweeps=100)` | `PseudoinverseResult`: `matrix`, `rank`, `cutoff` |
| `symmetric_indefinite(A, lower=True)` | `IndefiniteFactor`: Bunch-Parlett LDLᵀ with `A[p,p] = L D Lᵀ`; `lower_factor()`, `diagonal_factor()`, `permutation()`, `blocks()`, `is_singular()`, `singular_index()`, `solve(B)`, `slogdet()` |
| `symmetric_slogdet(A, lower=True)` | `SignedLogDet` (`sign` in {-1, 0, 1}, Float64 `logabsdet`) |
| `covariance_factor(V)`, `covariance_solve(V, B)`, `covariance_inverse(V)` | SPD covariance adapter: `CovarianceFactor` with `solve`, `inverse`, `lower_factor`, `order` |
| `fft(real, imag, n=None, norm="backward")`, `fft(real, ...)`, `ifft(real, imag, ...)` | `ComplexArray` (`real`, `imag`); `numpy.fft` semantics along the last axis |
| `fft_plan[dtype](n)` | Reusable `FFTPlan`; `execute(mut re, mut im, inverse=False)` is unnormalized and in place |
| `conjugate_gradient(op, b, rtol=1e-5, atol=0.0, max_iterations=None)` | `CGResult` (`solution`, `info`, `iterations`); SciPy `cg` with x0 = 0, no preconditioner |
| `lsqr(op, b, damp=0.0, atol=1e-6, btol=1e-6, conlim=1e8, iteration_limit=None)` | `LSQRResult` (`solution`, `istop`, `iterations`, `r1norm`, `r2norm`, `anorm`, `acond`, `arnorm`, `xnorm`); SciPy `lsqr` with x0 = 0 |
| `LinearOperator`, `DenseOperator(A)` | Matrix-free operator trait (`rows`, `columns`, `matvec`, `rmatvec` on Float64 vectors); dense wrapper copies A to Float64 |
| `compact_copy(A)` | Compact independent copy of a strided vector or matrix |

Shapes: a vector right-hand side `(n,)` gives a vector, `(n, k)` gives a
matrix; empty `(0, 0)` problems and zero right-hand-side columns are valid.
`rtol` and `atol` have no defaults: callers choose rank cutoffs explicitly.
Singular values or eigenvalues are retained when strictly above
`max(atol, rtol * largest)`.

## Storage and dtype

- Inputs may be strided (negative strides, offsets) and are never modified.
  Only the selected triangle is read for symmetric and triangular inputs;
  ignored entries may be NaN.
- Outputs keep the input dtype. QR, SVD, eigen, LDLᵀ and least squares compute
  in Float64 internally even for Float32. Cholesky, triangular solves and the
  covariance adapter compute in the input dtype. `slogdet` accumulates in
  Float64. Krylov solvers and `DenseOperator` work in Float64. FFT computes
  Float32 in Float32, like NumPy 2.
- In-place solves need a zero-offset, C-contiguous, exclusively owned B; a live
  shared view or overlap with the factor is rejected. A numerical failure
  during an in-place solve may leave B partially overwritten.
- Integer dtypes fail at compile time.

## Errors

Factorizations and solves raise `NumericalError` with `kind`, `operation` and
a zero-based `index` (`-1` if not applicable). Declare
`raises NumericalError` to keep the typed fields; converting to `Error` loses
them.

| Kind | Meaning |
| --- | --- |
| `shape` | Wrong rank, nonsquare input, incompatible right-hand side |
| `nonfinite_input` / `nonfinite_output` | NaN or infinity read, or produced by arithmetic |
| `singular` | Exact zero triangular pivot, or solve with a singular LDLᵀ factor |
| `not_positive_definite` | Nonpositive Cholesky pivot |
| `nonconvergence` / `invalid_iterations` | Iteration limit exhausted or negative |
| `invalid_tolerance`, `invalid_norm` | Bad `rtol`/`atol` or FFT `norm` |
| `layout` / `alias` / `storage` | In-place storage requirement violated; NuMojo error |

The covariance adapter and `leading_symmetric_eigenpairs` raise `Error` with a
`ValueError:` prefix. Krylov solvers raise `Error` prefixed `NumericalError:`
because operator callbacks may raise arbitrary errors. Unlike NumPy, FFT
rejects nonfinite input.

## Numerical limits

- No condition estimates, jitter, regularization or automatic solver fallback.
  Nearly singular SPD matrices may factor or fail depending on rounding; an
  exact-zero pivot check is not a conditioning diagnostic.
- Cholesky and triangular solves are unblocked scalar algorithms; intermediate
  overflow is reported even where a scaled algorithm would succeed.
- QR rank is a pivoted-R estimate, not an SVD rank; QR has no minimum-norm solve.
- SVD is cyclic one-sided Jacobi, not LAPACK `gesdd`/`gesvd`: singular vector
  signs and bases in repeated subspaces differ from NumPy.
- `symmetric_eigh` and `leading_symmetric_eigenpairs` use Householder
  tridiagonalization plus implicit-shift QL (JAMA `tred2`/`tql2`) on the full
  spectrum; eigenvector signs and repeated-eigenvalue bases are unspecified.
  `max_sweeps` caps QL iterations per eigenvalue.
- The indefinite factor uses complete Bunch-Parlett pivoting, not LAPACK's
  Bunch-Kaufman. An exactly zero Schur complement yields a singular factor
  that reconstructs A, reports `slogdet` (0, -inf) and refuses to solve.
- `covariance_factor` requires an exactly symmetric, finite, positive-definite
  matrix; it does not symmetrize or regularize.
- FFT uses radix-2 for power-of-two lengths and Bluestein otherwise; error is
  O(eps log n). Do not share one `FFTPlan` across threads.
- Construct factors through the factories (`cholesky`, `fft_plan`, ...).
  Calling the `CholeskyFactor` or `FFTPlan` constructor directly from a
  function that converts errors to `Error` crashed the Mojo 1.0 compiler (not
  re-tested on 1.2). Do not mutate underscored fields.
- No GPU execution, sparse inputs or nonsymmetric LU/`slogdet`.
