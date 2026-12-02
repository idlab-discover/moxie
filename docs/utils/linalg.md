# Dense linear algebra (`moxie._linalg`)

Vendored from the sibling `mojo-linalg` repository (local, no public remote):
main `e88175a` plus the
`feat/linear_model-krylov` branch; validation is in
[linalg-validation.md](linalg-validation.md), sources and reuse decisions in
[linalg-provenance.md](linalg-provenance.md), the covariance adapter and
`leading_symmetric_eigenpairs` in [linalg-covariance.md](linalg-covariance.md).
Special functions moved to [`moxie._special`](special.md).

The implemented CPU API uses `numojo.NDArray[DType.float32]` and
`NDArray[DType.float64]` directly. Array outputs retain input dtype; spectral and indefinite kernels use
explicitly documented Float64 workspaces.
The toolchain and NuMojo are Moxie's (`pixi.toml`); MAX is a transitive NuMojo
dependency, not a factorization backend. The algorithms call
Mojo `std.math.sqrt`, `log` and `isfinite`; no foreign numerical runtime is used.

```mojo
from numojo import Shape, zeros
from moxie._linalg import cholesky, triangular_solve


def main() raises:
    var a = zeros[DType.float64](Shape(1, 1))
    a.unsafe_set(0, 4)
    var b = zeros[DType.float64](Shape(1))
    b.unsafe_set(0, 6)
    var factor = cholesky(a)
    var x = factor.solve(b)              # [1.5]
    var l = factor.lower_factor()        # [[2]], independent copy
    var y = triangular_solve(l, b)       # [3]
```

Run the contracts with `pixi run test _linalg` and the comparisons with
`pixi run parity linalg`.

## Implemented calls

| Call | Behavior |
| --- | --- |
| `cholesky(A, lower=True)` | Factor the selected symmetric triangle of square A; return owned `CholeskyFactor[dtype]` |
| `factor.order()` | Matrix order n |
| `factor.lower_factor()` | Deep copy of canonical L, including zero upper triangle; A = L Lᵀ even when the input selected the upper triangle |
| `factor.solve(B)` | Independent solution of A X = B; reuses factor |
| `factor.solve_inplace(mut B)` | Overwrite exclusive compact B, reusing factor |
| `triangular_solve(T, B, lower=True, transpose=False, unit_diagonal=False)` | Solve one triangular system, op(T) X = B, into independent storage |
| `triangular_solve_inplace(T, mut B, ...)` | Same modes, overwriting exclusive compact B |
| `compact_copy(A)` | Independent compact logical copy of a vector or matrix, including strided views |

Options following the arrays are keyword-only. Vector RHS `(n,)` stays a vector;
multiple RHS `(n,k)` stays a matrix. Empty `(0,0)` factors, empty vectors, and
zero RHS columns are supported. Factor copies use `.copy()` and own independent
NuMojo buffers. Underscored fields/modules are internal; directly mutating factor
storage bypasses the invariant and is outside the API.

`cholesky` is unblocked, column-oriented scalar Cholesky. Its returned storage is
always lower triangular. There is no rank estimate, condition estimator, jitter,
regularization or fallback to another solver. Nearly singular positive matrices
may either factor or fail according to input-dtype rounding; an exact zero-pivot
check is not a conditioning diagnostic. Triangular solves use scalar substitution.
Intermediate overflow is reported, even if a more sophisticated scaled algorithm
could have found a representable answer. No universal extreme-conditioning or
underflow accuracy guarantee is made.

## Storage, mutation and workspace

All array metadata must be valid NuMojo metadata. Immutable operations support
positive/negative strides and offsets. They read only the selected triangle;
unit-diagonal solves do not read the diagonal. Ignored entries may contain NaNs.
Logically read entries must be finite. Array offsets are applied by NuMojo, once.

Immutable entry points preserve all inputs on success and failure. In-place
entry points require zero-offset C-contiguous, writable, managed, exclusively
owned NuMojo storage; live shared views are rejected using NuMojo's reference
count. Known overlap with T/factor is rejected. Raw externally manufactured
aliases and concurrent mutation are outside this contract. Shape, finite-input,
layout, alias and zero-pivot checks happen before mutation. A subsequent
nonfinite arithmetic result may leave B partially overwritten; discard it.
A failed Cholesky constructor never returns a usable factor.

Element storage requirements are explicit for this scalar implementation:

| Operation | New array element storage | Algorithm scratch |
| --- | --- | --- |
| Cholesky | n² input-dtype elements in factor | 0 |
| Independent triangular/factor solve | n*k elements (n for vector RHS) | 0 |
| In-place triangular/factor solve | 0 | 0 |
| Factor snapshot/copy | n² elements | 0 |
| Compact copy | logical input size | 0 |

Metadata and error machinery are not included in those element counts. There is
no caller scratch buffer to size or reuse for these scalar kernels. In-place
solves reuse B; factorization consumes an immutable input and allocates its factor.
No allocation-free claim extends to all runtime internals without allocator
profiling. In-place/consuming Cholesky and explicit workspace APIs for future
blocked algorithms remain unimplemented. No unchecked integer-size constructor
is added; all inputs must already be valid, allocated NuMojo arrays.

## Failures

APIs raise `NumericalError` with `kind`, `operation`, and a zero-based `index`
(`-1` when not applicable). For selected-triangle finite checks, index is the
row of the canonical lower representation, not a flattened element offset.
NuMojo errors convert to kind `storage`, with their text in `operation`.

| Kind | Meaning |
| --- | --- |
| `shape` | Wrong rank, nonsquare factor input or incompatible RHS rows |
| `nonfinite_input` | A logically read input is NaN/infinite |
| `singular` | Exact zero triangular diagonal, with pivot index |
| `not_positive_definite` | Nonpositive computed Cholesky pivot, with pivot index |
| `nonfinite_output` | Arithmetic produced a nonfinite result, with affected row/pivot index |
| `layout` / `alias` | In-place storage requirement violated |
| `storage` | Underlying NuMojo operation raised an error |

Unsupported dtypes fail at compilation. Callers needing structured fields should
catch at the numerical call or propagate `raises NumericalError`; conversion to
a generic `Error` loses typed access. On Mojo 1.0, directly invoking the generic
`CholeskyFactor` constructor from a function that implicitly converts its error
to generic `Error` can crash the compiler. Use `cholesky(A)` as shown above,
or place the direct constructor inside an explicit `try`/`except` handler.
The factory, direct constructor with handler, and both consumer paths are tested.
This compiler limitation and its reproducer are retained in `docs/private/`.

QR/SVD, minimum-norm least squares and symmetric operations are documented below.
See [validation](validation.md) for executed checks and numerical limits.

## QR and SVD factories

`qr(A)` returns owned `QRFactor[dtype]`: `q()` is (m,k), `r()` is (k,n),
`permutation()` is an independent List of n zero-based column indices, k=min(m,n).
`A[:, permutation] = Q R`. The algorithm is Businger–Golub column-pivoted
Householder QR with recomputed trailing column norms. The diagonal signs of R
are unspecified. `rank(rtol=..., atol=...)` counts absolute R diagonals strictly
above max(atol, rtol*largest_abs_diagonal); this is a QR rank estimate, not an
SVD rank or a complete orthogonal decomposition. QR does not supply a
minimum-norm solve. `rows()` and `columns()` give the original shape.

`svd(A, max_sweeps=100)` returns owned `SVDFactor[dtype]` with independent
`u()` (m,k), `singular_values()` (k,), `vt()` (k,n) snapshots, descending
nonnegative values, original `rows()`/`columns()`, and completed `sweeps`.
`A = U diag(s) Vt`. This is cyclic one-sided Jacobi, not gesdd/gesvd.
Wide matrices operate on a logical transpose. Zero columns receive orthogonal
completion. Vector signs and bases within repeated singular subspaces are
unspecified. No driver-name aliases exist.

Both factories accept finite logical matrix entries, including strided views,
and leave inputs unchanged on success and failure. Copies of factors own deep
NuMojo copies. Empty shapes produce economy factors with k=0, no spectrum and
no rank. Singular/zero input is valid. No partial factor escapes failure.
`max_sweeps < 0` raises `invalid_iterations`; an exhausted limit raises
`nonconvergence` with the completed sweep count in `index`. A zero limit accepts
only problems with fewer than two working columns. Orthogonality certificate
failure also raises `nonconvergence`. Unrepresentable output raises
`nonfinite_output`. Unsupported input rank raises `shape`.

These scalar kernels use Float64 arithmetic/scratch even for Float32; outputs
retain input dtype. QR uses m*n + 2*m*k Float64 elements plus n integer pivots,
and output m*k+k*n elements. SVD uses h*k+k*k+k Float64 elements (h=max(m,n))
and output m*k+k+k*n elements. All arrays are NuMojo NDArrays. Snapshots and
factor copies allocate independently. There is no caller workspace framework.
Jacobi compares normalized column correlations with 8e-16*max(h,1); scale-aware
norms avoid squared-norm overflow/underflow. When a rotation angle underflows,
the limiting small-column projection is evaluated at its own scale. Extremely
small relative singular values remain rounding-sensitive; rank is always a
caller cutoff decision. No universal relative accuracy claim is made.

## Minimum-norm least squares

`least_squares(A, B, rtol=..., atol=..., max_sweeps=100)` factors A by SVD.
For reuse call `svd(A).solve(B, rtol=..., atol=...)`. Both return
`LeastSquaresResult[dtype]` with owned `solution`, integer `rank`, and Float64
`cutoff`. B `(m,)` produces `(n,)`; B `(m,c)` produces `(n,c)`. The solution is
`V diag(1/s_retained) U.T B`, the minimum-norm solution of the retained-spectrum
problem. Singular values are available from the reusable SVD factor.

Both tolerances are required finite nonnegative Float64 values; invalid values
raise `invalid_tolerance`. Retain s **strictly above**
`cutoff = max(atol, rtol * s_max)` computed in Float64 from the published spectrum.
Overflow of this product yields +infinity and retains nothing. Zero/empty
spectra have rank zero. With `(0,n)` A the solution is zero; with `(m,0)` it has
zero rows. Zero RHS columns are accepted. No estimator-specific default cutoff,
condition estimate, regularization or residual statistic is supplied. A zero
cutoff may retain tiny rounding residuals in nominally deficient inputs; callers
must select cutoffs appropriate to their data.

B may be strided and is immutable; all logical entries must be finite. Solves
allocate k*c Float64 projection scratch and n*c output elements. The factor is
unchanged and independently reusable. Nonfinite intermediate/output arithmetic
raises `nonfinite_output` without returning a solution. Scaled RHS projection
handles uniform extreme scales; this is not an overflow-proof extended-range
accumulator for arbitrary cancellation. QR-only minimum-norm solve is absent.

## Symmetric eigen factors and pseudoinverse

`symmetric_eigh(A, lower=True, max_sweeps=100)` returns an owned
`SymmetricEigenFactor[dtype]`. `eigenvalues()` returns ascending **signed** values;
`eigenvectors()` returns matching orthonormal columns. `order()` reports the
dimension and `sweeps` the most implicit-QL iterations any eigenvalue needed.
The algorithm is Householder tridiagonalization plus implicit-shift QL (JAMA
1.0.3 tred2/tql2) in Float64 work, after scaling by the largest selected
magnitude; it is not SYEVD. It replaced mojo-linalg's cyclic Jacobi after a
comparison against `scipy.linalg.eigh` (same accuracy, 100-750x faster from
n=20; `docs/private/linalg/eigh-compare/`).
Only the selected triangle is read or checked. Ignored entries can be nonfinite.
Every output and snapshot retains input dtype and owns its storage.

`factor.pseudoinverse(rtol=..., atol=...)`, or
`symmetric_pinv(A, rtol=..., atol=..., lower=True, max_sweeps=100)`, returns
`PseudoinverseResult[dtype]` with owned `matrix`, `rank` and Float64 `cutoff`.
The threshold is max(atol, rtol*max(abs(eigenvalues))); retain magnitudes strictly
above it, and invert the **signed** eigenvalues. Tolerance validation and overflow
semantics match least squares. The zero matrix has zero pseudoinverse and rank;
empty (0,0) input yields empty factors and pseudoinverse, with cutoff=atol.
At nonzero cutoffs, Penrose identities refer to the retained-spectrum matrix.

Inputs, including valid strided views, remain immutable. Factor copies and
snapshots are independent. Repeated-eigenvalue bases and vector signs are
unspecified; compare invariant subspaces. No partial factor is returned after
failure. Iteration-limit, finite-input/output and shape errors follow SVD's
contracts (square matrices are required). `max_sweeps` caps QL iterations per
eigenvalue, so zero accepts only already-diagonal input.
Orthogonality certificate failures raise `nonconvergence`.

Eigen construction allocates one n² Float64 work array, two n-length Float64
vectors, n integer ordering indices, and n²+n output-dtype elements.
Pseudoinverse allocates n² output elements with scalar Float64 accumulation.
A QL step deflates when |offdiag| <= eps * max(|diag|+|offdiag|). Extreme mixed spectra,
subnormal results and eigenvalues below rounding error have no universal relative
accuracy guarantee; cutoffs apply to the computed published spectrum.

## Symmetric-indefinite factors

`symmetric_indefinite(A, lower=True)` constructs an owned
`IndefiniteFactor[dtype]` by scalar Bunch–Parlett complete-pivoting LDLᵀ.
At each step it selects the largest absolute trailing diagonal when that is
at least alpha=(1+sqrt(17))/8 times the largest absolute off-diagonal entry;
otherwise it selects the 2×2 block containing that off-diagonal entry.
This is complete symmetric pivoting, not LAPACK's Bunch–Kaufman implementation.
The 2×2 block has bounded, nonzero scaled determinant; it is never replaced
by an SPD Cholesky solve.

`lower_factor()`, `diagonal_factor()`, `permutation()` and `blocks()` return
independent snapshots. With p=permutation, **A[p,p] = L D Lᵀ**; L is unit lower
triangular and D explicitly contains the 1×1/2×2 diagonal blocks. `blocks()[k]`
is 1 for a scalar block, 2 for a two-row block start, and 0 for its second row.
`order()` gives n. Factor copies own independent NuMojo arrays and pivot Lists.
`solve(B)` returns independent vector/matrix solutions preserving RHS shape and
dtype, and supports strided B and repeated solves.

Only the selected triangle is read. Inputs are immutable, including on failure.
Float64 working arithmetic uses two n² work arrays; final L and D use 2*n²
input-dtype elements plus two n-element integer Lists. A solve uses n*c Float64
scratch plus n*c output elements. No caller workspace is required.

An exactly zero remaining Schur complement produces a **complete singular
factor**, with zero scalar D blocks. `is_singular()` is true and
`singular_index()` is its first zero block position; otherwise the index is -1.
Such a factor still reconstructs A but every solve raises `singular`, including
zero-column RHS. Empty factors are nonsingular and solve empty RHS. No partial
factor escapes arithmetic/representation failure, which raises
`nonfinite_output`; input nonfinite values raise `nonfinite_input`.
A nonzero computed pivot that underflows to zero in output dtype is rejected.
Exact singularity is not a conditioning diagnostic: no rcond, inertia-based
condition estimate or forward-error guarantee is computed. Near singularity is
subject to rounding, and an exact mathematical dependency may appear as a tiny
nonzero pivot. Extreme intermediate overflow is reported rather than hidden.

## Signed log determinant

`cholesky(A).slogdet()` and `symmetric_indefinite(A).slogdet()` reuse accepted
factors. `symmetric_slogdet(A, lower=True)` is the indefinite-factor convenience
factory, including singular inputs. They return `SignedLogDet` with integer
`sign` (-1, 0, +1) and Float64 `logabsdet`. The scalar logarithm intentionally
uses Float64 accumulation for both input dtypes; factor/solution arrays preserve
their input dtype. Cholesky uses twice the sum of logarithms of L's diagonals.
LDLᵀ uses signed D blocks; simultaneous row/column permutations contribute no
sign. Each 2×2 determinant is evaluated after division by its largest entry,
then contributes `2*log(scale)+log(abs(normalized_det))`. Complete pivoting
bounds that normalized determinant away from zero. No determinant product is
formed, even for extreme-scale blocks.

A complete singular LDLᵀ factor returns `(0, -inf)`; empty factors return
`(1, 0)`. Cholesky rejects singular matrices at construction as before. These
are ordinary determinants, not pseudo-determinants, and take no rank cutoff.
There is no nonsymmetric LU/slogdet API. Factor methods allocate no new numerical
array elements; the convenience factory has LDLᵀ's allocation behavior.

Construct factors through the documented factories. Fieldwise storage initializers
and underscored fields are internal; mutating them bypasses factor invariants.

## Discrete Fourier transforms

`fft(real, imag, n=None, norm="backward")`, `fft(real, n=None, norm=...)` (real
input, zero imaginary part) and `ifft(real, imag, n=None, norm=...)` transform
each row of a matrix (or a vector) along the last axis and return an owned
`ComplexArray[dtype]` with independent C-contiguous `real` and `imag` arrays.
Definitions, `n` crop/zero-pad behavior and the `norm` modes (`backward`,
`ortho`, `forward`) are those of `numpy.fft.fft`/`ifft` with `axis=-1`.
Inputs may be strided views and are unchanged.

Power-of-two lengths use iterative radix-2 Cooley-Tukey; every other length
uses Bluestein's chirp-z algorithm over a power-of-two convolution of length
M >= 2n-1. Twiddle and chirp factors are evaluated directly in Float64 (chirp
angles reduced as pi*(k^2 mod 2n)/n) and rounded to the working dtype; Float32
computes in Float32 like NumPy 2. Normwise error is O(eps log M).

`fft_plan[dtype](n)` returns a reusable `FFTPlan` whose
`execute(mut re: List, mut im: List, inverse=False)` performs an unnormalized
in-place length-n DFT. A plan owns O(M) factors and scratch; do not execute one
plan from several threads concurrently. Prefer the factory over the direct
constructor from functions raising a generic `Error` (the Mojo 1.0 compiler
crash described under Failures also applies here).

Errors: `shape` (rank other than 1/2, mismatched real/imag shapes, n < 1),
`invalid_norm`, `nonfinite_input` (row index), `nonfinite_output`. Unlike
NumPy, nonfinite inputs are rejected, following this library's input contract.

## Krylov solvers (matrix-free)

`conjugate_gradient(op, b, rtol=1e-5, atol=0.0, max_iterations=None)` and
`lsqr(op, b, damp=0.0, atol=1e-6, btol=1e-6, conlim=1e8, iteration_limit=None)`
are statement-level translations of SciPy 1.18.1 `scipy.sparse.linalg.cg`
(x0 = 0, no preconditioner) and `lsqr` (x0 = 0, no `calc_var`), BSD-3-Clause.
They reach the matrix only through a `LinearOperator` (`rows`, `columns`,
`matvec`, `rmatvec` on Float64 `NDArray` vectors); `DenseOperator(A)` wraps a
Float32/Float64 matrix as a compact Float64 copy (m*n elements). Work vectors
and results are Float64 regardless of the source dtype (SciPy's LSQR also
upcasts dense float32 operators). `CGResult` has `solution`, `info` (0 or the
exhausted limit, default 10n) and `iterations`; `LSQRResult` has `solution`,
`istop` (SciPy codes 0-7), `iterations` (default limit 2n), `r1norm`,
`r2norm`, `anorm`, `acond`, `arnorm`, `xnorm`. CG stops when
||r|| < max(atol, rtol ||b||) before an iteration, like SciPy. Errors
(shape, tolerance, nonfinite input/output) raise `Error` with a
`NumericalError:` prefix, since operator callbacks may raise arbitrary errors.
`tests/krylov.mojo` checks both against Cholesky/SVD solutions (tall, damped
via the augmented system, wide minimum-norm), zero right-hand sides, limits,
custom operators and errors. SciPy trace parity (coefficients and LSQR
iteration counts) is exercised by the Moxie ridge consumer's sklearn parity.
