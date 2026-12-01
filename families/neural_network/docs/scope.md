# Supported neural-network scope

The family is owned by Moxie. Dense Float32/Float64 BernoulliRBM supports fit,
transform, fit_transform, Gibbs sampling, pseudolikelihood, typed parameters,
cloning and feature names. For incremental fitting, a Float64 model accepts both
batch dtypes. A Float32 model accepts Float32 batches after ordinary fit.
See the [RBM scope](../algorithms/rbm/docs/scope.md) and
[native persistence API](../algorithms/rbm/docs/api.md#native-persistence).

The [MLP estimators](mlp.md) implement ordinary fit with dense Float32/Float64
features, integer, Boolean and integral floating-point single-label
classification, typed multilabel indicators, single- and multi-output
regression, optional sample weights,
L-BFGS, SGD and Adam. SGD and Adam also
support one-epoch `partial_fit`. All three solvers support warm-start refitting.
SGD and Adam support validation-set early stopping. See the
[engine scope](../shared/mlp_engine/docs/scope.md) for private trainer coverage.

Dense finite rank-2 inputs, both dtypes and arbitrary valid strides use NuMojo
storage and Moxie RNG. Both MLPs expose a sample-weight request for routed
incremental updates, and MLPClassifier also exposes a classes request.
Sparse inputs, implicit densification, Python reflection,
and pandas are unsupported. Persistence is available only for
BernoulliRBM. RBM's typed and named `set_params` overloads, `fit`, and
`partial_fit` return a mutable borrow of the model.

`pixi run neural-network-check` validates native lifecycle/error/ownership
contracts, six private RBM kernel cases with full RNG state, six public RBM
fit/refit/transform/score/Gibbs cases, three Float64 incremental cases, RBM
lifecycle sequences in both dtypes (partial_fit/Gibbs after fit, fresh Float32
batches on a Float64 model, a shared
explicit RNG context, verbose output text, n_iter=0, set_params refit, strided
input), RBM pipeline/union/clone composition, 32 MLP initialization/packing
cases, 40 dense MLP forward/gradient fixtures, and L-BFGS and stochastic
training fixtures, and 84 public MLP fits with native state, clone, pipeline
and weighted CV contracts. The same check compares 252 warm-start snapshots
and 56 validation-stopping fits against the pinned reference. Incremental
checks compare 200 direct sequence snapshots and sixteen routed
`MultiOutputClassifier` component snapshots against the same reference.
They also compare 26 Boolean-label and 26 integral floating-label snapshots
and exercise the native incremental traits and request lifecycle.
It also checks core ownership,
licenses and an isolated public consumer. Tolerances are Float32 3e-5 and Float64 2e-12 for RBM;
MLP parameters use relative 1e-14 and absolute 1e-15. These account for scalar
arithmetic and text output rounding on the bounded fixtures. They do not prove
complete estimator parity or performance. Batch objective tolerances are in
the [focused MLP checks](../shared/mlp_engine/docs/scope.md).

The oracle remains local scikit-learn at
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. Validation executes its original method
bodies; learning and prediction remain pure Mojo.
