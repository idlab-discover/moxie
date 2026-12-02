# `moxie._linalg` source provenance and reuse decisions

Imported from mojo-linalg `e88175a` (`docs/provenance.md`); the Krylov solvers
come from its `feat/linear_model-krylov` branch (SciPy 1.18.1 `cg`/`lsqr`
translations, BSD-3-Clause, `LICENSES/SciPy.txt`). `src/mojo_linalg/` is now
`src/moxie/_linalg/`. Paths below to `tools/`, `docs/design.md`,
`docs/private/`, `benchmarks/` and `references/` are in the mojo-linalg
checkout, except the compiled oracle described in
[linalg-validation.md](linalg-validation.md#reference-oracle).

`tools/sources.lock.json` pins NuMojo, LAPACK and Eigen revisions. `pixi run sources`
verifies clean source checkouts, records all tracked source hashes in
`references/manifest.json`, and preserves their original notices in
`references/notices/`. Generated native build metadata additionally hashes every
owned Mojo source module and `pixi.lock`.

Runtime uses the unmodified pinned NuMojo source, Mojo standard math functions,
and the compatible Mojo/MAX toolchain. NuMojo owns array allocation, shape,
stride, offset, copy and view lifetime. The compact-copy fast path delegates to
NuMojo `.copy()` only when backing storage and logical compact storage coincide.
Measured before/after copy results are retained under `benchmarks/`; larger
strided backing must not be copied accidentally. No general-purpose container or
foreign runtime implementation was introduced.

The scalar Cholesky and substitution code in `src/mojo_linalg/` was written for
this library's contract using textbook recurrences. It does not copy a sibling
module wholesale or import a sibling namespace. The read-only audit of existing
kernel-ridge and decomposition work informed scope and revealed interface gaps;
exact paths, revisions/hashes and observations are in `docs/design.md` and
`docs/private/reuse/`. The existing owners remain in place until a separate
consumer migration. No ownership or acceptance claim is made for their APIs.

LAPACK 3.12.1 POTRF/POTRS/TRTRS and reference BLAS are compiled for evaluation;
Eigen 3.4.0 LLT/triangularView provide independent compiled comparisons. The
small C++ driver is local interchange code calling their APIs, not adapted
factorization source. LAPACK's failure index is one-based; the native API uses
zero-based indices. Eigen LLT exposes generic failure rather than a pivot index;
its triangular wrapper checks exact zero diagonals explicitly.

NuMojo's top-level notice is Apache-2.0 and individual headers also reference
LLVM exceptions; preserve both and inspect the exact file notices before any
future source adaptation. LAPACK retains modified BSD terms. Eigen retains its
MPL-2.0 and additional distributed notice files; the driver defines
`EIGEN_MPL2_ONLY`. Sibling sklearn BSD notices were inspected as audit context.
None of these third-party licenses assigns a license to this project itself.

## Rank-revealing and symmetric slices (2026-09-18)

Re-inspected the audited `qr_basis`, `dense_svd`, `symmetric_eigh`, and explicit
unavailable `gesvd` branch before selecting algorithms. The sibling audit's
source hashes/revisions remain in `docs/private/reuse/source-manifest.json`.
Its sklearn notice licenses the referenced randomized orchestration; it does
not establish a license for all locally authored decomposition kernels. No
sibling source is adapted. The new scalar kernels are implementations of the
standard Householder and Jacobi recurrences for this library's contracts.
NuMojo has no accepted pivoted QR/SVD primitive in the pinned source; its
unpivoted LU is unsuitable. All storage and views remain NuMojo-owned.

Evaluation adds LAPACK GEQP3/ORGQR and GESVD, and Eigen ColPivHouseholderQR
and JacobiSVD. These call the same pinned, locally compiled sources above;
no foreign implementation source is copied into the runtime. Their preserved
modified-BSD/MPL notices and exact build flags apply as before. Performance,
optimization and allocation profiling are explicitly deferred for this task.

Least-squares comparisons use LAPACK GELSD (divide-and-conquer SVD solve), GELSY
(complete orthogonal factorization), Eigen JacobiSVD and
CompleteOrthogonalDecomposition. Eigen QR/COD wrappers scale A and B explicitly
for extreme-scale tests; rank decisions of COD and SVD are compared only on
fixtures away from ambiguous boundaries. Native cutoff-boundary tests exercise
the library's own strict published-spectrum rule. No foreign runtime is linked.

Symmetric comparison calls LAPACK SYEVD and Eigen SelfAdjointEigenSolver;
Eigen's evaluation wrapper scales the selected symmetric input and rescales
values. Signed spectral inversion is evaluation adapter code, checked separately
with Penrose identities. Native symmetric Jacobi is newly implemented here.

Indefinite native code implements the scalar complete-pivoting Bunch–Parlett
selection rule and block Schur updates. It is not adapted from LAPACK DSYTF2's
Bunch–Kaufman code, which was inspected for block/permutation conventions.
Evaluation calls LAPACK SYSV; Eigen FullPivLU is the independent symmetric-system
solve oracle (Eigen LDLT's lack of general 2×2 indefinite pivots makes it an
unsuitable sole oracle). The Eigen wrapper scales both sides before solving.

Signed log comparisons call LAPACK POTRF/SYTRF and Eigen LLT/FullPivLU, accumulating
logs of factors without determinant products. Native scalar logs use pinned
Mojo std.math.log. Its measured Float64 extreme-argument error is documented in
validation.md; the source-level log probe is private evaluation evidence.
