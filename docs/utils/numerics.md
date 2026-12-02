# Dense storage and operations

Module `moxie.utils.extmath` (`src/moxie/utils/extmath.mojo`), the counterpart of
`sklearn.utils.extmath`; tests in `tests/utils/numerics/`. Follow
[live-source policy](../family-development.md). Builds use current
NuMojo sources through shared assembly; Pixi locks retain compatible Mojo/MAX.
Numax remains preferred CPU numerical backend; this contract defines accepted
NuMojo storage and operation-specific fallbacks, not universal NumPy parity.

## Dense conventions

Use `numojo.NDArray[DType.float32]` or `NDArray[DType.float64]` directly;
`numojo.Shape` and `numojo.Item` supply shape/index metadata. Samples occupy
rows and features columns. Targets remain separately shaped by each estimator.
Dtype is a compile-time parameter, not a runtime promotion policy. Kernels
require valid NuMojo metadata; manually corrupting shape/strides is outside the
contract. No replacement generic container is introduced.

Borrow input arrays for computation. Use `.copy()` for independent fitted
snapshots. Explicit `.view()` shares mutation and retains buffer lifetime after
the original array is destroyed. Both behaviors have Float32/Float64 tests. A strided view copy preserves its
layout and copies the upstream backing buffer; do not budget that copy solely
from the smaller logical view size.
An owned return moves between consumer modules; the consumer
probe verifies shared-view mutation remains visible to its producer.

Slicing, `.reshape(...)`, `.T()` and `.astype[...]()` allocate independent data
in the tested cases. They must not be assumed to be free views. A real strided
view uses `.view_with_layout(shape, strides, offset)`; strides are **element
counts** in the tested implementation. Positive and negative strides, and nonzero offsets, are tested for
mutation, copying and numerical operations. Keep arbitrary layout construction
in the storage-owning layer. Public estimators should document any
materialization and avoid retaining mutable caller aliases as fitted snapshots.
Concurrent mutation and overlapping in-place operations are not approved.

## Operation matrix

| Operation | Evaluation result and use |
| --- | --- |
| Creation, deep copy, explicit shared views | Adopted: native ownership/lifetime tests pass in both dtypes |
| Elementwise multiply and column broadcast subtraction | Adopted for finite matrices, including singleton/tall/wide/strided inputs; eager centering is a concise baseline, not the fastest measured path |
| Global `numojo.sum` | Ordinary finite cases and empty sum pass; accumulation stays in input dtype; not a stable/widened reduction guarantee |
| `numojo.mean` | Explicit `returned_dtype=dtype` is required for same-dtype centering; output default is Float64, but intermediate sum still uses input dtype |
| `numojo.sum(A, axis)` | Excluded as a general operation: 1-D axis use raises and a singleton output can terminate the process |
| `moxie.utils.extmath.sum_axis2d` | Matrix-only axis reduction, axes -2 through 1; Float64 accumulation and input-dtype output, supports empty reduced dimensions |
| `moxie.utils.extmath.row_squared_norms` | Matrix-only fused squared norms; no matrix-sized intermediate; Float64 products/accumulation, input-dtype output |
| Two-dimensional matrix multiplication | Adopted as a correctness-tested baseline for finite rank-2 inputs: Gram and rectangular products pass; throughput is below NumPy on measured large cases |
| Vector/batched matrix products | Outside the approved rank-2 subset: vector-vector `@` returns a `(1, 1)` matrix rather than a NumPy scalar (contract-tested); general batch broadcasting is not promised |
| `numojo.dot` | Not adopted: since NuMojo 0.12 a vector dot reduces to a 0-D scalar like NumPy (contract-tested); no Moxie caller needs it yet |
| `solve`, inverse, unpivoted LU | Excluded as general solvers: a nonsingular zero-pivot case produces NaNs |
| Variance/ddof | Excluded: validates ddof against unrelated dimensions; do not infer sklearn variance semantics |
| NuMojo random sampling | Excluded for estimator random_state: caller-seeded API unavailable and sampling reseeds internally |
| Sparse, QR/SVD/Cholesky/eigen/least squares | Not supplied by this engine; see ownership below |

**Why `extmath` keeps two kernels (2026-12-02).** When `moxie._dense` moved
here, dropping `sum_axis2d` and `row_squared_norms` for library calls was
considered. `numojo.sum(A, axis)` (NuMojo 0.12.0) still fails the
singleton-axis probe (`negative_contracts.py`) and accumulates in the input
dtype. Numax reductions operate on Numax arrays, not NuMojo `NDArray`, so using
them would add a conversion copy per call. The kernels allocate only their
output. `pow_float64` is a scalar libm wrapper, not an array reduction.

The two custom kernels use validated matrix loop bounds, NuMojo strides and
NuMojo's offset-aware access. They allocate only the result array. Widening
Float32 arithmetic is an explicit adaptation: results can differ in low bits
from NumPy's Float32 accumulation. NaNs and infinities propagate; callers apply
estimator-specific finite-input rules. Kernels raise Mojo `Error` with a
`ValueError` prefix for invalid rank/axis rather than Python exception objects.

This is not a replacement for sklearn's `row_norms` API: sparse dispatch,
unsquared norms and array-API namespaces are not exposed. No general solver,
RNG or sparse API returns a placeholder result.

## Scalar transcendental imports

`moxie.utils._libm` (`src/moxie/utils/_libm.mojo`) is the one scalar-libm
module: `exp` (Float32/Float64 SIMD) and `pow_float64`, both lowered through
LLVM's `llvm.exp`/`llvm.pow` intrinsics to the platform libm (glibc, as NumPy
on this platform). Before 2026-12-02 the same role was split over
`numax.core.libm.exp` (19 runtime modules), `moxie._linalg._math.exp`,
`moxie._dense.pow_float64` and about a dozen private `llvm.exp`/`llvm.pow`
wrappers; the wrappers now import from `_libm` under their old local names.

Measured on Mojo 1.2.0 (2026-12-01, x86-64 Linux, `-O3`) against NumPy/SciPy
on glibc over about 8,000 Float64 points per function, spanning subnormals to
1e300 plus dense grids near 1 (method: bit-exact grids, ulp distance):

| `std.math` Float64 | Max error | Use |
| --- | --- | --- |
| `log`, `log1p`, `log10`, `expm1` | 1 ulp | call `std.math` directly |
| `erf` | 2 ulp (same as Numax) | call `std.math` directly |
| `exp` | 2.6e6 ulp (3e-10 relative); wrong for subnormal results | `moxie.utils._libm.exp` |
| `pow` / `**` | 1.5e6 ulp (2e-10 relative) | `moxie.utils._libm.pow_float64` |
| `erfc` | 255 ulp up to x = 20; 1e-2 relative in the subnormal tail | not used |
| `lgamma` | 204 ulp near its root at 2 (2.6e-14 relative) | not used |

**Why the platform libm over Numax `exp` (2026-12-02).** Over 2,000,000
inputs (half uniform in [-745, 745], half in [-20, 20]) Numax `core.libm.exp`
and glibc `exp` differ in 190,930 Float64 results. On 3,000 of those checked
against 200-bit mpmath, glibc is correctly rounded on 2,981 and Numax on 19.
Numax's `exp` falls back to `std.math.exp` below Float64; in Float32 it
differs from glibc `expf` on 871,522 of 2,000,000 inputs, including
overflow/underflow classes. Raw data: `docs/private/libm/`.

Float32 `log` is within 3 ulp (identical to Numax). Mojo 1.2 made `log`
accurate (it was off by up to 2e7 ulp on 1.0); `exp` and `pow` were not fixed.
`tools/check_std_math_precision.py` rejects direct `std.math` `exp`/`pow`
imports in production code. Check caller-specific edge semantics and pinned
scikit-learn parity when migrating callers. The scalar tolerance does not
determine the tolerance of an estimator or a composition. Kernel ridge's
dtype-generic polynomial kernel still calls `llvm.pow` inline, and a few
modules keep `llvm.log` wrappers; both compute the same libm result.

Composing rounded `log`, multiplication and `exp` for powers amplifies
rounding error for large products and needs extra logic for negative bases
and signed zero, so `pow_float64` uses [LLVM's power intrinsic](https://releases.llvm.org/18.1.4/docs/LangRef.html#llvm-pow-intrinsic).
Neighbors uses it for general Minkowski powers and ClassicalMDS for Minkowski
dissimilarities; both verify against the pinned reference.

### Pow accuracy probe

Run `pixi run parity numerics` (which builds `builds/tests/utils/numerics/pow_driver`),
then `pixi run python tests/utils/numerics/pow_accuracy.py`. The probe checks
agreement within one ULP of the 100-digit Decimal reference rounded to
Float64. It includes subnormal bases and results, representable exponents
around underflow and overflow, and negative bases with integer exponents.
Zero signs, infinities, and NaN classification are checked separately. Keep
approximate floating-point flags disabled for numerical parity.

### Exp and log accuracy probe

Run `pixi run parity special` (which builds `builds/tests/_special/libm_driver`),
then `pixi run python tests/_special/libm_accuracy.py`, to compile Numax `exp` and Mojo 1.2 `std.math.log` and
compare their scalar CPU results with Python `decimal` at 100-digit precision,
rounded to binary64. Input and output fixtures preserve the binary64 bit
patterns, including signed zeros and subnormals. The one-ULP bound applies to
the deterministic test cases, which cover representable neighbors of range
reduction boundaries, values near one for `log`, random inputs and extreme
magnitudes.

The check also requires `exp(±0) = 1`, `exp(-inf) = +0`,
`exp(+inf) = +inf`, `log(±0) = -inf`, `log(1) = +0`, and
`log(+inf) = +inf`. NaN inputs and negative arguments to `log` produce
NaN. The test checks underflow to zero and overflow to infinity at the
sampled boundaries. This is CPU evidence for the scalar Float64 overloads. On 2026-12-01 (Mojo
1.2.0, then Numax `exp`) both passed: exp 10,409 values and log 10,249 values,
max 1 ULP; rerun 2026-12-02 with `moxie.utils._libm.exp`: see below.

## Validation

Run `pixi run test utils`, `pixi run test-fail utils` and `pixi run parity numerics`.
Parity executes original sklearn `row_norms` from the recorded reference;
Python/NumPy/SciPy remain tooling. Tests cover ownership, strides, empty axes,
NaNs and numerical errors. Float32 tolerances: 3e-5; Float64: 1e-12 for tested
bounded inputs. Negative probes retain singleton-axis reduction and seeded-RNG
exclusions. New compositions need owner-local evidence.

Benchmarks/profiling: `tests/utils/numerics/tools/benchmark.py`, `profile.py`,
`allocations.py`, `memory_checks.py`, `scaling.py`, `call_costs.py`.
Keep commands, flags, versions, hardware and raw results under ignored
`benchmarks/` or `profiling/`. Historical timings are not current guarantees.

## Other owners

- [RNG](random.md): `moxie.utils._random`.
- [Covariance solves](../../src/moxie/_linalg/__init__.mojo): `moxie._linalg`.
- [Labels](multiclass.md): `moxie.utils.multiclass`.
- [Special functions](special.md): `moxie._special`.
- [Categorical columns](../categorical.md): `moxie._categorical`.
- [Assembly](../../shared/assembly/docs/assembly.md): one composed namespace.

Sparse storage remains unavailable here. Each owner documents its supported
operations; importing shared storage does not approve other NuMojo routines.
