# Optimization sources and reference builds

> Imported from the sibling `mojo-optimize` repository (local, no public remote),
> branch `feat/linear_model-nnls` at `e8c7a09`; `src/mojo_optimize/` is now
> `src/moxie/_optimize/`. Tests, fixtures and parity scripts are in `tests/_optimize/`
> ([validation](optimize-validation.md)). Paths to `tools/`, `docs/private/`,
> `benchmarks/`, `profiling/`, `tests/consumers/` and `tests/probes/` refer to
> the mojo-optimize checkout; those were not imported.

Use the exact implementation behind the pinned oracle for behavioral checks,
and an independent library for algorithmic comparison. Preserve source notices,
pin revisions and follow mojo-optimize's `docs/EVALUATION.md`. Links to main are discovery
pointers; versions below are inspected examples, not presumed oracle pins.

Stage-00 resolved pins, local build commands, and compatibility findings are in
[PROVENANCE.md](optimize-provenance.md); consumer requirements are in
mojo-optimize's `docs/CONSUMERS.md`.

| Behavior | Source implementation | Build and comparison considerations |
| --- | --- | --- |
| L-BFGS-B bounds, projected gradients, working memory and stopping | [SciPy v1.15.3 C L-BFGS-B](https://raw.githubusercontent.com/scipy/scipy/v1.15.3/scipy/optimize/__lbfgsb.c), [header](https://raw.githubusercontent.com/scipy/scipy/v1.15.3/scipy/optimize/__lbfgsb.h), [authors' original source/releases](https://users.iems.northwestern.edu/~nocedal/lbfgsb.html) | C core with BSD-3-Clause notice and BLAS/LAPACK calls; SciPy header/build includes Python/NumPy coupling. Build the relevant SciPy source release, or make a narrow documented native harness preserving dependencies. Original Fortran is also useful. |
| Independent bounded and unbounded solvers | [LBFGS++ source](https://github.com/yixuan/LBFGSpp), [L-BFGS-B implementation](https://github.com/yixuan/LBFGSpp/blob/master/include/LBFGSB.h) | MIT C++ headers using Eigen; compile a standalone objective driver locally. Iteration trajectories/defaults may differ from SciPy even when both converge. |
| Unconstrained limited-memory updates and line searches | [libLBFGS](https://github.com/chokkan/liblbfgs), [C implementation](https://github.com/chokkan/liblbfgs/blob/master/lib/lbfgs.c) | MIT C source with native build files. This is not a bound-constrained implementation. Compare curvature updates, line-search modes and failure status. |
| Broader independent optimizer design | [ensmallen](https://github.com/mlpack/ensmallen), [optimizer contracts](https://ensmallen.org/docs.html) | BSD-3-Clause C++ headers/Armadillo; compile objective drivers. Useful separation of mechanisms from objectives; its SGD/Adam options are later references, not current scope. |
| Future NNLS comparison, outside the initial library scope | [SciPy v1.16.0 NNLS C source](https://raw.githubusercontent.com/scipy/scipy/v1.16.0/scipy/optimize/__nnls.c), [Eigen unsupported NNLS](https://libeigen.gitlab.io/eigen/docs-nightly/unsupported/classEigen_1_1NNLS.html) | Lawson-Hanson references; pin the actual oracle release and inspect per-file notices. The C source needs numerical dependencies. Active-set NNLS is still assigned to the least-squares child; no ownership change is implied here. |

## Mathematical reading

Start with the original authors' [L-BFGS-B project and publications](https://users.iems.northwestern.edu/~nocedal/lbfgsb.html)
and the algorithms cited in the pinned SciPy and libLBFGS sources. Follow their
line-search and limited-memory derivations, then map each mathematical state to
a tested native representation. Name the implemented variant, not only its acronym.

## Concrete consumers and existing evidence

Resolve from this project root:

- `../moxie-gaussian_process/shared/kernels/`: likelihood objectives, bounded
  hyperparameters and restarts; numerical optimizer is missing.
- `../moxie-neural_network/shared/mlp_engine/`: parameter packing exists;
  backpropagation and objective construction remain family work. Its L-BFGS
  request must be compared with the actual sklearn/SciPy optimizer selection.
- `../moxie-linear_model/shared/smooth_engine/`: smooth objectives/gradients,
  Hessian products and solver branches are still unfinished. Generic L-BFGS/B
  will not complete Newton or all linear solver dispatch.
- `../session-plan/.runs/blocker-research/optimization-rng.md`: detailed source
  findings and known objective/RNG distinctions.

The exact pinned sklearn commit is `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
Read its `gaussian_process`, `neural_network/_multilayer_perceptron.py` and
`linear_model/_linear_loss.py` to understand consumers; do not import their
estimator policy into the standalone optimizer. Match the actual SciPy package
version in each oracle environment, not a newer branch by assumption.
