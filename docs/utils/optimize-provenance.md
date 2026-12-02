# Source and toolchain provenance

> Imported from the sibling `mojo-optimize` repository (local, no public remote),
> branch `feat/linear_model-nnls` at `e8c7a09`; `src/mojo_optimize/` is now
> `src/moxie/_optimize/`. Tests, fixtures and parity scripts are in `tests/_optimize/`
> ([validation](optimize-validation.md)). Paths to `tools/`, `docs/private/`,
> `benchmarks/`, `profiling/`, `tests/consumers/` and `tests/probes/` refer to
> the mojo-optimize checkout; those were not imported.

Source pins and SHA-256 digests are in `tools/sources.lock.json`. `tools/prepare.py`
fetches absent checkouts, verifies every recorded file and revision before use,
and keeps originals under ignored `references/`. The private manifest is copied
to `docs/private/source-manifest.json`. No project license is inferred from these
third-party licenses.

| Input | Pin | Use / notice |
| --- | --- | --- |
| NuMojo | `515fb2856f0ecf3d2740a34d958fe168183e1129`, package manifest 0.10.0 | Runtime storage; upstream `LICENSE` is Apache-2.0; source headers additionally reference LLVM exceptions. Preserve both the license text and all headers. The package initializer's version string says V0.9.0; use the revision and manifest, not that string. |
| SciPy | v1.18.1, commit `e4e854eaa8f18d807cd3496028e257e36caa93cc` (annotated tag object `c2df8ace0d9859f090e79058b2bd2ffc584f19e6`) | Test-only L-BFGS-B C core and headers, unmodified; BSD-3-Clause `LICENSE.txt`. |
| LBFGS++ | `1695839b5c4c3448ca13680ff954d7606c7e3d0f` | Test-only C++ headers; MIT `LICENSE.md`, with upstream author notices. |
| libLBFGS | `5ad02fbefefdeff339ab03635e673571055a0644` | Algorithm/line-search study only, not a runtime dependency or an additional compiled oracle; MIT `COPYING`. |
| Eigen | 3.4.0, conda build `h54a6638_2` | Test-only LBFGS++ dependency; MPL-2.0 headers and `COPYING.MPL2`. Exact artifact/hash in `pixi.lock`. |
| OpenBLAS | 0.3.34, pthreads; LP64 BLAS/LAPACK 3.11.0 interface packages | Test-only SciPy linkage; package licenses and LAPACK notices copied to `references/notices/`. Exact artifacts/hashes in `pixi.lock`. |

The SciPy source path in this version is `scipy/optimize/src/lbfgsb.c`, not the
older `__lbfgsb.c` discovery path. `tools/build_references.py` builds this file with
its own unmodified `lbfgsb.h`, `blaslapack_declarations.h`, and
`scipy/_build_utils/src/scipy_blas_defines.h`. No Python wrapper or NumPy ABI is
needed. The driver supplies reverse-communication state and LP64 OpenBLAS symbols.
The separately installed consumer wheel is not used to satisfy the local build
requirement. Core-version matching does not certify all Python-wrapper behavior.

## Current toolchain and storage

The user explicitly requested a downgrade from Mojo 1.1.0 to **1.0.0**.
This project now pins Mojo 1.0.0 (`ed45d567`) and MAX 26.5.0 on the stable channel.
`tools/prepare.py` copies verified NuMojo source unchanged. The previous replacement
of `Atomic[DType.uint64]` with `Atomic[UInt64]` was removed. Source manifests and
`pixi.lock` are the reproducible inputs; sibling environments were not changed.

Native tests establish the used Float32/Float64 storage subset: independent copies,
shared views, lifetime after owner destruction, strided input copy, repeated state
use, and two independently assembled solver consumers. This is not approval of
all NuMojo routines. The old 1.1 incompatibility is historical evidence only.

Correctness builds use Mojo `-O2 --target-cpu=x86-64`, default floating-point
settings and no added fast-math flags. C/C++ references use
`-O2 -fno-fast-math -ffp-contract=off`; Eigen threading is disabled and OpenBLAS/OMP
threads are one during fixture execution. These settings are not claimed to be
identical across languages. CPU/compiler/ISA/linked-package metadata is retained
in `builds/*-environment.json`. Host-optimized builds remain future work.

## Reference-only instrumentation

`tools/build_references.py` copies the pinned LBFGS++ headers into
`builds/LBFGSpp/include`. Its L-BFGS header gains an observer call immediately after
each line search and before stopping checks. The driver records accepted iterates;
its benchmark observer is a no-op. Two public accessors expose existing reset and
workspace dimension for setup-cost measurement. No numerical update, stopping
rule, or bound-constrained implementation is changed. The exact patch logic is in
the build script and a notice is emitted beside the copied headers. Original
source and MIT notices stay under `references/LBFGSpp`.

## Trace and evaluation scope

`tests/_optimize/fixtures/problems.json` is the input authority; the native build generates
a Mojo fixture module from it. Reference drivers receive those same persisted
values. Inputs are deterministic and require no random generator.

Reference CSV columns are `event,evaluations,iterations,x0,x1,f,g0,g1,status`.
`evaluation` rows include rejected trials. SciPy additionally emits `accepted`
on `NEW_X`, and a final native task message (401 on the accepted fixtures).
LBFGS++ evaluation rows use iteration -1, and final status -1 means its API
does not expose a reason enum. The instrumented L-BFGS path emits accepted rows;
its L-BFGS-B path still exposes only evaluation and final rows. Do not infer
L-BFGS-B accepted steps or detailed reasons from that trace.

The stage-00 portion of `pixi run parity optimize` validates 10 foreign solver runs across quadratic and
Rosenbrock bounded/unbounded cases, feasibility/projected-gradient conditions,
objective/gradient consistency in every trace row, evaluation counters, and 8
native objective cases with finite differences in both dtypes. Reference final
coordinates use an absolute 2e-6 fixture tolerance and projected-gradient infinity
norm below 2e-7. Native analytic comparison uses 3e-5 for Float32 and 2e-12 for
Float64; finite differences use dtype-specific steps documented in the driver.
These tolerances apply to these fixtures, not arbitrary ill-conditioned problems.

Legitimate trace differences remain visible: unbounded Rosenbrock took 38 accepted
iterations / 46 evaluations in SciPy L-BFGS-B, 37 / 44 in LBFGS++ L-BFGS-B, and
41 / 52 in LBFGS++ L-BFGS. Those are stage-00 reference measurements. Native L-BFGS acceptance now has its
own traces and checks, described in [LBFGS.md](optimize-lbfgs.md), with raw evidence in
`builds/traces/lbfgs/` and `builds/lbfgs-parity-summary.json`. Raw CSVs and the summary are under `builds/traces/` and
`builds/parity-summary.json`.

## L-BFGS-B port and oracles

`src/mojo_optimize/_lbfgsb_core.mojo` and `lbfgsb.mojo` are a translation of the
pinned SciPy v1.18.1 `scipy/optimize/src/lbfgsb.c` (BSD-3-Clause, SciPy
`LICENSE.txt`; original L-BFGS-B 3.0 by Zhu, Byrd, Lu-Chen, Nocedal and
Morales) and of the control flow of `scipy/optimize/_lbfgsb_py.py` /
`_minimize.py`. BLAS/LAPACK calls are replaced by reference-order loops.
`tests/_optimize/reference/lbfgsb_driver.cpp` and `lbfgsb_benchmark.cpp` compile the
unmodified C core with a wrapper-equivalent driver. The installed
`scipy==1.18.1` / `numpy` Pixi packages (conda-forge, OpenBLAS) are used only by
`tests/_optimize/lbfgsb_parity.py` as the executable oracle; they are not runtime
dependencies. Mojo 1.0.0 / MAX 26.5.0 pins are unchanged by adding them.
