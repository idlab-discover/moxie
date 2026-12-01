# Rollup validation

Run from the Moxie root with its compatible locked Mojo 1.0.0 / MAX 26.5.0 environment:

```sh
pixi run neural-network-check
pixi run python families/neural_network/tools/integration.py rbm
pixi run python families/neural_network/tools/integration.py mlp
pixi run python families/neural_network/tools/integration.py mlp-incremental
pixi run python families/neural_network/shared/mlp_engine/tools/check.py parity
```

The combined check precompiles the full assembled Moxie namespace and compiles
RBM/MLP helper tests and examples. Native tests cover family capabilities, finite
input and shape validation, strides, ownership, refit, clone, errors and incremental
eligibility. Two isolated fixture consumers verify shared sources and reject
missing files and conflicting ownership. The `rbm` target compiles the RBM and
its direct composition tests and runs the kernel, estimator and lifecycle
comparisons. It checks Float32 batches in a fresh Float64 model, mixed-precision
updates after a Float32 fit, and exact Bernoulli samples and RNG continuation.
It checks native archive round trips in both dtypes and rejects malformed state.
The pinned lifecycle replay continues incremental fitting and Gibbs sampling
after restoring the native archive.
The `mlp` target compiles only the
public ordinary-fit, warm-start and validation-stopping MLP tests and their directly affected
compositions.
The `mlp-incremental` target compiles the public incremental trait and error
contracts and tests 200 successive estimator snapshots, including updates
after ordinary fit. It checks the next draw of explicit RNG streams,
class domains and missing classes. It also compares 16 component snapshots
from routed `MultiOutputClassifier` batches in both feature dtypes with integer
and integral floating-point class domains. The first batch supplies aliased
per-output class domains and sample weights. The next
batch supplies weights and uses the stored domains. The pinned oracle resolves
the class alias with the Python router and supplies the result through the
parent's explicit `classes` argument. The public comparison below applies the
same fitted-state and prediction tolerances to both routes.
It also checks Boolean targets in 26 snapshots across both feature dtypes,
including one-class and binary fits on reversed views, two-column indicators,
and weighted SGD and Adam updates starting with an incomplete batch domain.
The native checks verify Boolean predictions and classes through a
StandardScaler pipeline, and reject indicator widths whose column indices
cannot fit in the declared label dtype.

A further 26 snapshots compare integral Float32 and Float64 labels independently
of feature dtype with all three solvers. Cases include strided column targets,
weighted warm starts, zero-one matrices and two incremental calls with a
partially observed first domain. Class values and order match exactly. Native
checks also cover prediction dtype through a StandardScaler pipeline, rejection
of fractional and nonfinite targets, and preservation of the fitted state
after an invalid update.

Numerical comparisons run original method bodies from local scikit-learn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. They cover six RBM kernel workloads
with complete RNG state, six public RBM lifecycle workloads, three Float64
incremental workloads, 32 MLP initialization/packing cases, 40 MLP
forward/gradient fixtures, 76 L-BFGS fixtures and 206 stochastic training
snapshots, plus 84 public estimator fits, 252 warm-start snapshots, 56
validation-stopping fits and 200 incremental sequence snapshots. The validation
fixtures use the pinned shuffle splitters and cover weighted and unweighted
binary, one-class, multiclass and multilabel classification, squared-error single- and
multi-output regression, Poisson regression and adaptive SGD. They compare
validation history and the restored parameters.
The public comparison checks parameters, probabilities, predictions, weighted
scores, loss history, fitted metadata and warning text. It uses absolute and relative tolerances of 2e-5
for Float32 L-BFGS, 3e-6 for Float32 stochastic training and 2e-11 for Float64
to allow for rounding in the native reductions and accumulated solver steps.
For repeated Float32 L-BFGS fits, coefficient and intercept absolute tolerance
is 1e-3 and prediction and probability absolute tolerance is 5e-4. These bounds
account for the way rounding from the first Float32 solve affects subsequent
line searches. Metadata and loss comparisons retain the ordinary tolerances,
and class labels and warnings match exactly.
The weighted Float32 warm-start probe uses a reversed weight view with
cancellation to distinguish the Float32 and Float64 sums. It checks the
iteration count exactly and compares loss and parameters with absolute
tolerance 2e-6 for accumulated rounding in the initial solve.
The Float32 L-BFGS log-probability probe compares binary, multilabel and
multiclass predictions at ordinary and saturated logits. It checks that
finite log probabilities survive Float32 narrowing where probabilities
round to zero. It checks actual zeros as negative infinity and uses relative
tolerance 1e-7 for Float32 outputs and 2e-12 for Float64 log probabilities.
The StandardScaler pipeline also returns the same Float32 log probabilities
as the standalone model's Float64 result narrowed to Float32.
See [scope](scope.md) for exclusions.

The isolated public consumer receives only copied assembled dependencies and
probe files, and must produce byte-identical lifecycle output. Ownership checks compare module and license bytes with current
core owners. The standalone source is not a runtime or build dependency.

The focused MLP check validates forward propagation, batch losses and gradients,
and the L-BFGS, SGD and Adam trainers.

Run the regularization gallery in the notebooks environment with the locked
Mojo executable available:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run -e notebooks notebooks notebooks/neural_network/plot_mlp_alpha.ipynb
```

The gallery compiles the native MLP and scaler pipeline. It compares the
training loss, packed gradient, test probabilities and mesh probabilities at
the native fitted parameters against pinned scikit-learn on all 15 panels.
The gradient check uses the respective scaler outputs and holds the fitted
parameters fixed, with absolute and relative tolerances of `2e-12` for
Float64 preprocessing and backpropagation rounding.

Shorter fits restart from the same seed on both sides and check exact
iteration counts at limits of 6, 12, 24, 48 and 96 for all 15 panels. At the
four limits through 48, they also check training loss and test probabilities
with relative tolerance `2e-10` and absolute tolerance `2e-11`. The
probability check at 48 uses absolute tolerance `4e-10` for accumulated
rounding across independent fits. The largest difference observed at that
limit across the single-threaded OpenBLAS Haswell and Nehalem oracle runs
was `2.98e-10`. The notebook reports the numerical differences at each
limit, including 96, and identifies the panel with the largest test
probability difference.

Independent full-budget fits check exact iteration counts and test labels,
and compare training loss and test and mesh probabilities. They cover moons
and circles at the two largest regularization strengths and the linearly separable
dataset at alpha `sqrt(10)`. The latter uses a probability absolute tolerance
of `2e-8` to cover the drift observed across OpenBLAS dispatch and independent
solves. All other probability and loss comparisons between independent fits
use an absolute tolerance of `2e-11`. The relative tolerance is `2e-10`.
For the other ten panels, the report records optimizer iterations, final
losses, accuracies, and label and probability differences from the independent fits.
