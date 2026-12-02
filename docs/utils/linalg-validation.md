# `moxie._linalg` validation

Imported from mojo-linalg `e88175a` (`docs/validation.md`). The public contract
is [linalg.md](linalg.md). The tests live in `tests/_linalg/`:

```sh
pixi run test _linalg              # native contracts (incl. krylov, covariance, symmetric_eigh)
pixi run test _linalg --negative   # integer and Int64 dtypes must fail to compile
pixi run parity linalg             # LAPACK/Eigen, NumPy, SciPy and sklearn comparisons
```

`pixi run parity linalg` builds every program in `tests/_linalg/` into
`builds/tests/_linalg/` (`-O3 --fp-mode=contract=off`) and runs
`covariance_parity.py`, `reference_parity.py`, `parity.py`,
`spectral_parity.py`, `least_squares_parity.py`, `symmetric_parity.py`,
`indefinite_parity.py`, `slogdet_parity.py` and `fft_parity.py`. Raw inputs and
outputs land in `builds/tests/_linalg/`. Paths below that read `builds/<x>`
refer to that directory. The source-consumer probes (`tests/consumers/{a,b}`),
benchmarks and toolchain-handoff notes stayed in mojo-linalg.

## Reference oracle

The comparison scripts call compiled foreign drivers from
`references/mojo-linalg/` (ignored): `reference-`, `spectral-`,
`least-squares-`, `symmetric-`, `indefinite-` and `slogdet-` each in a
`-lapack` and an `-eigen` build, plus `reference-metadata.json` (commands,
compiler versions, CPU, linkage). Their C++ sources are in
`tests/_linalg/reference/`. They link Reference LAPACK 3.12.1
(`6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca`, serial reference BLAS, LP64
LAPACKE) and Eigen 3.4.0 (`3147391d946bb4b6c68edd901f2add6ac1f31f8c`,
`EIGEN_MPL2_ONLY`, `EIGEN_DONT_PARALLELIZE`), built with
`-O2 -fno-fast-math -ffp-contract=off`. Licenses: `LICENSES/LAPACK.txt`;
Eigen is MPL-2.0 and only used here. To rebuild them, check out mojo-linalg at
`e88175a`, run `pixi run sources` and `pixi run python tools/build_references.py`
there, then copy those 12 binaries and `builds/reference-metadata.json` into
`references/mojo-linalg/`. The suite reports itself skipped while
`references/mojo-linalg/reference-lapack` is missing.

The original mojo-linalg validation notes follow; `tools/`, `docs/private/`
and `benchmarks/` there refer to the mojo-linalg checkout. The symmetric eigensolver
they describe as Jacobi is now tred2/tql2 (see [linalg.md](linalg.md)).

## Native boundary and contracts

`tests/_linalg/contracts.mojo` covers NuMojo shared-view lifetime, deep copies and moved
factors, compact logical copies of views, positive/negative strides and offsets,
independent factor snapshots, vector/matrix RHS, repeated solves, all eight
triangular mode combinations, selected-triangle NaNs, ignored unit diagonals,
empty matrices and zero RHS columns. It checks structured shape, nonfinite,
zero-pivot, non-SPD, overflow and alias/layout failures, and preservation of inputs.
Both Float32 and Float64 are instantiated. Native tests include diagonal scales
up to 1e±30 / 1e±200 and the scalar `[4] -> [2]`, `[2] x = [6] -> [3]` examples.

In mojo-linalg, the consumers under `tests/consumers/{a,b}` exercised the original APIs plus every new factor/solve family
from distinct generated include roots containing identical owned library and
verified NuMojo source. Compilation runs from each consumer directory. No Moxie
namespace or sibling source is included. These are source consumers under the
same pinned toolchain, not a claim of cross-version binary ABI compatibility.

## Differential correctness

`tools/build_references.py` locally builds pinned Reference LAPACK 3.12.1 with its
serial reference BLAS, real single/double routines and LP64 LAPACKE. It compiles
Eigen 3.4.0 separately with `EIGEN_MPL2_ONLY` and `EIGEN_DONT_PARALLELIZE`.
Exact source commits/hashes/notices are managed by `tools/prepare_sources.py`.
No prebuilt Python numerical wheel substitutes for a source reference.

`tests/_linalg/parity.py` persists seed 7102026 and all generated inputs, then executes
Mojo, LAPACK and Eigen on identical data. Its 286 cases produce 858 backend checks:
orders 1, 2, 5, 16 and 48, one/three RHS columns, all triangular modes, both input
triangles, singular/non-SPD failures, and SPD systems scaled by 1e±25 (Float32)
or 1e±180 (Float64). Fixtures are intentionally well-conditioned except explicit
failure cases; native tests separately cover extreme diagonal conditioning.
The independent Python residual oracle uses `math.fsum`, not a numerical solver.

Each backend must pass componentwise backward-error checks; Cholesky must also
reconstruct the selected symmetric matrix. Scaled residual/reconstruction bounds
are 2e-5 / 2e-13 for Float32/Float64. Native/reference factor and solution agreement
is assessed separately at 4e-5 / 5e-13 relative to each output block's max magnitude.
These are fixture bounds, not universal accuracy guarantees. Failed factors must
not be serialized; native and LAPACK pivot indices must agree after translation.
Eigen Cholesky failure has no pivot index. Raw inputs/outputs and exact errors
are in `builds/parity/`. The separate 20 analytic harness checks remain in
`tests/_linalg/reference_parity.py` and `builds/reference-results/`.

Native correctness builds use `-O2 --fp-mode=contract=off`; foreign drivers use
`-O2 -fno-fast-math -ffp-contract=off`. CMake also records compiler-package baseline
CPU flags. Native commands/source hashes and foreign commands, compiler versions,
CPU/ISA, lock hash, CMake cache and runtime linkage are in
`builds/native-metadata.json` and `builds/reference-metadata.json`. System libm and
Pixi Fortran/quadmath linkage are recorded; foreign libraries are evaluation only.

## Measurements and limits

The pyperf harness invokes native timed regions that exclude setup, text parsing
and process startup. Factorization, compact copy, NuMojo copy, allocating repeated
solve and in-place repeated solve are measured separately. Solve modes include
identical RHS refill work; in-place solve has no new array-element allocation.
Public factor snapshot allocation is excluded from factor timing. No timer is
wrapped around Python solver calls.

```sh
pixi run python tools/benchmark.py  # in mojo-linalg; benchmarks were not imported --processes 1 --values 3 --warmups 1 --loops 4 \
  -o benchmarks/first-pass.json
```

Run `pixi run test _linalg` and `pixi run parity linalg` first. Short diagnostic runs are noisy;
they guide local implementation decisions and do not establish a throughput claim.
The initial compact-copy loop was much slower than NuMojo's bulk copy on 128x128
contiguous arrays. The implementation now reuses NuMojo copying for exact compact
backings and caches strides for scalar substitution. Baseline and revised raw
measurements are retained under `benchmarks/`.

Deferred performance work: optimized-build comparison, foreign-kernel timings
and allocator/workspace profiling. Future numerical work includes broader
difficult-conditioning/subnormal guarantees and blocked/in-place factorization APIs. There is no condition estimate,
scaled overflow-recovering triangular solver or universal stability guarantee.

## Toolchain and compiler caveat

The user authorized pinning this project to Mojo 1.0.0 / MAX 26.5.0. Its NuMojo
0.10.0 probe passes locally. Historical 1.1.0 Atomic failures remain in
`builds/numojo-compat-1.1.log` and `docs/private/HANDOFF-mojo-1.1.md`; sibling
source/locks were never changed. The owner's previously recorded NumPy 2.5.3 /
SciPy 1.18.1 configuration remains in `docs/private/reuse/python-reference.txt`,
but is not the parity oracle for this implementation.

A Mojo 1.0 compiler bug affects a direct typed-raising generic factor constructor
when errors implicitly convert to generic Error. Use the tested `cholesky(A)`
factory, or catch the constructor's error explicitly. Both valid paths are tested;
the original crash and successful explicit-handler reproducer are retained in
`docs/private/`. This does not block the supported factory API.

## Ordered extension: QR/SVD

256 deterministic QR/SVD fixture/operation pairs pass analytic reconstruction,
orthogonality, permutation and ordering checks across native Mojo, compiled
LAPACK GEQP3/ORGQR/GESVD and Eigen ColPivHouseholderQR/JacobiSVD.
`pixi run python tests/_linalg/spectral_parity.py` reproduces them, persisting inputs and
results under builds/spectral-cases. Both dtypes include tall/square/wide, zero,
duplicate columns, near dependence, repeated spectra, 1e±25/1e±200 scales and
mixed-scale diagonal cases. The independent Eigen QR wrapper normalizes input
by max magnitude and rescales R: unscaled Float32 Eigen QR underflows on the
persisted 2x1 1e-25 case. Native tests cover empty shapes, negative-stride views,
independent factors/snapshots, exact QR cutoff boundaries, nonfinite input and
explicit iteration exhaustion. Both isolated consumers instantiate both factors.
SVD stores normalized directions separately from column lengths to prevent
subnormal cancellation debris in deficient matrices from stalling rotations.
Performance and allocation profiling are deferred by user instruction.

Minimum-norm solves: 128 persisted fixtures pass native SVD solve versus compiled
GELSD, GELSY, Eigen JacobiSVD and Eigen COD, including scaled normal-equation
residuals and agreement of minimum-norm solutions/ranks. Reproduce with
`pixi run python tests/_linalg/least_squares_parity.py`. Native tests additionally check
`[[1,1]] [2] -> [1,1]`, sqrt(2) spectrum, vector and strided matrix RHS, zero and
empty shapes, cutoff equality/adjacent retention, invalid tolerances and cutoff
overflow. Nearly dependent fixtures use cutoffs above the small cluster; exact boundary
semantics are tested natively. Mixed-scale systems also exercise rank truncation.
Eigen COD must receive its threshold before compute(), so its right transforms
match the declared rank; the wrapper enforces that order.

Symmetric eigen/pseudoinverse: 240 persisted cases pass native versus source-built
SYEVD and Eigen SelfAdjointEigenSolver. The checks include ascending signed
spectra, orthogonality, reconstruction, grouped invariant-subspace projectors,
and all four Penrose identities. Fixtures cover both selected triangles,
rotated repeated/clustered spectra, deficient and zero matrices, both dtypes,
and 1e±25 / 1e±200 scales. Native tests add empty input, poisoned ignored
triangles, negative strides, ownership, signed inverse, exact cutoff boundaries,
nonfinite input and explicit nonconvergence. Both isolated consumers exercise
factorization and signed pseudoinverse. Reproduce with
`pixi run python tests/_linalg/symmetric_parity.py` and `pixi run test _linalg`.

Indefinite solves: 100 persisted cases pass native versus SYSV and Eigen
FullPivLU. Native output is additionally checked against A[p,p]=L D Lᵀ,
including explicit block descriptors and permuted 2×2 pivots. Both dtypes,
selected triangles, multi-RHS, singular cases and uniform extreme scales are
covered. Native tests verify factor reuse/copies, strided RHS, ignored-triangle
NaNs, empty/zero-column RHS and complete singular-factor reconstruction.
`pixi run python tests/_linalg/indefinite_parity.py` reproduces the comparisons.

176 signed log determinant cases pass against compiled LAPACK POTRF/SYTRF and independent Eigen
LLT/FullPivLU reference factors. Native tests include singular `(0,-inf)`, empty
`(1,0)`, signed 2×2 pivots and the ±921.0340371976183 diagonal examples. The
Float64 reference comparison bound is 2e-9 per matrix order: the pinned Mojo
`std.math.log(1e-200)` differs from system libm by about 1.84e-10, independently
of factorization (probe and output retained in docs/private/ and builds/).
This standard-math precision limit is included in the published fixture bound;
no alternate foreign runtime is used. Float32's bound is 3e-5 per matrix order.

`tests/_linalg/advanced_contracts.mojo` also checks unrepresentable factors, preservation
of failed-call inputs, tiny-scale solves, both sides of relative cutoff equality,
invalid RHS shape/nonfinite values and singular factor reconstruction. The full
`parity` task now runs every numerical driver, including the original suite.

The subnormal-angle regression `[[1e100,1e-220],[0,1e-220]]` verifies the small
singular value remains about 1e-220. A rounded subnormal angle divided back by
its ratio can stall at 100 sweeps; the normalized Jacobi update uses the analytic
limiting projection coefficient below a 1e-150 norm ratio. This changes no rank
cutoff and preserves the small singular value.

Final total: **1,186 persisted fixture/operation cases** across the six parity
suites, plus the 20 independent analytic reference-harness checks. All native
suites, examples and both isolated consumers pass. Final serial-run evidence is
in `builds/final-native-test.log` and `builds/final-parity-checks.log`; source and
lock hashes match the compiled workspace. No performance task was run for this
extension.

## FFT extension

`tests/_linalg/fft.mojo` checks impulse and pure-tone spectra for 16 lengths (powers of
two, primes and composites), round trips under all norms, Parseval for `ortho`,
crop/pad, strided views, plan reuse and every error kind in Float32/Float64.
`tests/_linalg/fft_parity.py` (part of `pixi run parity linalg`, NumPy 2.5.3 as a validation
dependency) compares 792 cases (22 lengths 1-1024, complex/real/1e8-scaled data,
fft/ifft, three norms, both dtypes) with `numpy.fft` and, for n <= 128, an
exactly summed (`math.fsum`) DFT. Bound per row:
`||native - reference||_inf <= 8 eps log2(M) ||x||_2 * norm_scale`; the worst
observed error is 0.29 of that bound (Float64) and 0.13 (Float32).
