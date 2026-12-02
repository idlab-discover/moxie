# `moxie._optimize` validation

`moxie._optimize` is vendored mojo-optimize (`feat/linear_model-nnls`,
`e8c7a09`): L-BFGS ([optimize-lbfgs.md](optimize-lbfgs.md)), L-BFGS-B
([optimize-lbfgsb.md](optimize-lbfgsb.md)), NNLS ([optimize-nnls.md](optimize-nnls.md))
and the shared objective contract ([optimize-contracts.md](optimize-contracts.md)).
Source pins and licenses: [optimize-provenance.md](optimize-provenance.md),
[optimize-references.md](optimize-references.md).

```sh
pixi run test _optimize      # contracts, lbfgs, lbfgs_edges, lbfgsb_edges, nnls, numojo_compatibility
pixi run parity optimize     # trace parity against compiled SciPy/LBFGS++ and SciPy 1.18.1
```

`numojo_compatibility.mojo` characterizes the NuMojo storage the solvers rely
on. Under mojo-optimize's NuMojo 0.10 `numojo...products.dot` of two vectors
returned elementwise products; under Moxie's NuMojo 0.12 it returns the 0-d inner
product, and the test now states that. The solvers keep their own Float64
accumulation and do not call it.

`pixi run parity optimize` builds every program in `tests/_optimize/` into
`builds/tests/_optimize/` (`-O3 --fp-mode=contract=off`; mojo-optimize used
`-O2 --target-cpu=x86-64`) and runs, in order:

- `fixture_modules.py`: fails if `persisted_fixtures.mojo` or
  `lbfgs_fixtures.mojo` no longer match `fixtures/problems.json` /
  `fixtures/lbfgs.json` (regenerate with `--write`).
- `lbfgs_parity.py`: accepted-step traces, Wolfe conditions, counts and
  statuses against LBFGS++ and the SciPy L-BFGS-B C core.
- `lbfgsb_parity.py`: 23 persisted bound-constrained fixtures against the
  compiled SciPy C core and `scipy.optimize.minimize(method='L-BFGS-B')`.
- `nnls_parity.py`: 16 deterministic problems in both dtypes against SciPy's
  `__nnls` C source.

Raw traces and summaries land in `builds/tests/_optimize/`.

## Reference oracle

The parity scripts run compiled drivers from `references/mojo-optimize/`
(ignored). Their sources are `tests/_optimize/reference/`:

- `scipy-reference`, `lbfgsb-reference` (`driver.cpp -DSCIPY_REFERENCE`,
  `lbfgsb_driver.cpp`) link SciPy's `scipy/optimize/src/lbfgsb.c`;
- `nnls-reference` (`nnls_driver.c`) links `scipy/optimize/src/nnls.c`;
- `lbfgspp-reference` (`driver.cpp`) uses LBFGS++
  `1695839b5c4c3448ca13680ff954d7606c7e3d0f` (MIT) with Eigen and an
  observer call added after each line search (mojo-optimize
  `tools/build_references.py`).

SciPy sources are scipy/scipy `e4e854eaa8f18d807cd3496028e257e36caa93cc`
(1.18.1, BSD-3-Clause, `LICENSES/SciPy.txt`). Build the three SciPy drivers
with

```sh
pixi run python tests/_optimize/reference/build.py /path/to/scipy-checkout
```

which uses `-O2 -fno-fast-math -ffp-contract=off` and links the pixi
environment's LAPACK/BLAS (OpenBLAS); it records commands and linkage in
`references/mojo-optimize/reference-environment.json`. On 2026-12-02 the
drivers were rebuilt this way from mojo-optimize's `references/scipy` checkout,
because the originals linked an OpenBLAS from mojo-optimize's removed pixi
environment. `lbfgspp-reference` needs Eigen headers this environment lacks; it
was copied unchanged from mojo-optimize `builds/` (no shared-library
dependencies beyond libc/libstdc++). The suite reports itself skipped while
`references/mojo-optimize/nnls-reference` is missing.
