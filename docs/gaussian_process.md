# Gaussian processes (`moxie.gaussian_process`, mirrors `sklearn.gaussian_process`)

`GaussianProcessRegressor`, `GaussianProcessClassifier` (Laplace, binary and
multiclass OvR/OvO) and the full `moxie.gaussian_process.kernels` module are
implemented in pure Mojo. Dense input is a rank-2 NuMojo `NDArray` of Float64
(default) or Float32; Float32 is widened and all arithmetic and outputs are
Float64. Typed structured inputs (e.g. `List[String]` with a native sequence
kernel) are supported through dedicated estimators. Factorizations come from
`moxie._linalg` and bounded L-BFGS-B from `moxie._optimize`.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `GaussianProcessRegressor` | implemented (dense) | Alias of `GenericGaussianProcessRegressor[DType.float64, FminLBFGSB]`; use `GenericGaussianProcessRegressor[DType.float32]` for Float32. `kernel=None`, `alpha=1e-10`, `optimizer=FminLBFGSB()`, `n_restarts_optimizer=0`, `normalize_y=False`, `copy_X_train=True`, `n_targets=None`, `random_state=None`. |
| `GaussianProcessClassifier` | partial | `GaussianProcessClassifier[dtype, label]`; Bool, Int32, Int64 or integral Float32/Float64 labels (no strings). Built-in L-BFGS-B or `None` only. `predict_proba` raises for multiclass OvO, as in sklearn. |
| `kernels.Kernel` | implemented | Type-erased composable kernel value; `copy()` is sklearn `clone`. |
| `kernels.ConstantKernel`, `WhiteKernel`, `RBF`, `Matern`, `RationalQuadratic`, `ExpSineSquared`, `DotProduct` | implemented | Typed leaves with sklearn defaults; `+`, `*`, `**`. `Matern` supports general `nu` (native Bessel K). |
| `kernels.PairwiseKernel` | partial | String metrics and `precomputed`; no Python callable metrics. |
| `kernels.Sum`, `Product`, `Exponentiation`, `CompoundKernel` | implemented | Functions returning `Kernel`. Nested compound operators are rejected. |
| `kernels.Hyperparameter` | implemented | Alias of `HyperparameterSpec`; value type always numeric. |
| `kernels.KernelOperator` | adapted | No base class; use `k1()` / `k2()`. |
| `kernels.NormalizedKernelMixin`, `StationaryKernelMixin`, `GenericKernelMixin` | not implemented | Python mixins; a native kernel implements `KernelContract` (`diag`, `is_stationary`, `requires_vector_input`) instead. |

Native additions: `GenericGaussianProcessRegressor`,
`DenseGaussianProcessRegressor[K]` (typed dense custom kernel),
`StructuredGaussianProcessRegressor[K]`,
`StructuredGaussianProcessClassifier[K, Sample]`, `KernelContract`,
`KernelEvaluation`, `kernels.KernelLike`, `Kernel.from_custom`,
`kernels.Bounds`, `kernels.KernelParams`, `kernels.ParamValue`,
`GaussianProcessRegressorParams`, `GaussianProcessClassifierParams`,
`PredictionResult`, `LikelihoodResult`, `LatentMoments`,
`OptimizationResult`, `LogMarginalLikelihood`, `GPROptimizer`,
`FminLBFGSB`, `GaussianProcessSearchAdapter`, and the traits
`GaussianProcessRegressorAPI`, `GaussianProcessClassifierAPI`,
`GaussianProcessPosterior`, `GaussianUncertainty`.

## Usage

```mojo
from moxie.gaussian_process import GaussianProcessRegressor
from moxie.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

var gpr = GaussianProcessRegressor(ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.01),
                                   n_restarts_optimizer=2, random_state=0)
gpr.fit(X, y)                                   # X (n, d), y (n,) or (n, t)
var r = gpr.predict(Xt, return_std=True)        # r.mean, r.std.value()
var cov = gpr.predict(Xt, return_std=False, return_cov=True).covariance.value()
var draws = gpr.sample_y(Xt, 5)
var lml = gpr.log_marginal_likelihood(theta, eval_gradient=True)  # .value, .gradient
```

## Differences from scikit-learn

- `predict` with uncertainty returns a `PredictionResult` (mean plus optional
  std or covariance; both flags true raises). `log_marginal_likelihood` returns
  `LikelihoodResult`; it takes a mutable receiver so `clone_kernel=False` can
  update `kernel_` (the cached posterior is kept).
- Single-target prior prediction keeps a 1-D mean even for one query (sklearn
  returns 0-D); `sample_y` works on a single query where the pinned sklearn
  raises.
- `copy_X_train=False` still stores an independent copy.
- `random_state`: integer seeds, `None` for Moxie's shared process stream, or a
  borrowed mutable `RandomState` on `fit(X, y, rng)` / `sample_y(X, n, rng)`
  (GPR only). Omitted `sample_y` state is integer 0.
- Custom optimizers are structs implementing `GPROptimizer`, not callables.
- Warnings print to stderr; GPR also keeps fit `ConvergenceWarning`s in
  `convergence_warnings_`. Indefinite posterior covariance in `sample_y` prints
  a `RuntimeWarning` and still draws.
- Kernel properties are methods: `theta()`, `bounds()`, `n_dims()`,
  `hyperparameters()`, `hyperparameter(name)`, and named leaf accessors such as
  `RBF().hyperparameter_length_scale()`. `kernel(X, Y)` returns covariance;
  `evaluate(X, eval_gradient=True)` returns covariance and gradient.
  `get_params` returns ordered `KernelParams`; `set_param("k1__k2__length_scale", v)`
  updates nested values.
- `CompoundKernel` splits theta per child on set/clone (the pinned setter reads
  an absent `k1`). GPC OvO likelihood checks per-pair blocks, correcting the
  pinned check for four or more classes.
- Estimator `get_params` / `set_params` use typed records and named updates;
  wrap nullable values in an inner `Optional` to clear them (e.g.
  `kernel=Optional[Kernel](None)`).
- GPC `n_jobs` is accepted but components fit serially; `0` raises for
  multiclass. Fitted metadata are methods: `classes_()`, `n_classes_()`,
  `kernel_()`, `base_estimator_()`, `log_marginal_likelihood_value_()`,
  `get_classes()`. `has_predict_proba` reports availability for the fitted
  strategy. At zero latent variance `predict_proba` uses the finite limit.
- Hyperparameter search uses `GaussianProcessSearchAdapter` (Float64
  candidates for `alpha` and nested numeric kernel parameters such as
  `kernel__k1__k2__length_scale`) with `GridSearchCV`.
- `sample_y` uses an SVD factor; individual draws can differ from NumPy by an
  orthogonal transform while having the same distribution.

## Known gaps and numerical limits

- No sparse input, `feature_names_in_`, metadata routing / `set_score_request`,
  `__sklearn_tags__`, pickle or Python kernel subclassing.
- GPC: no string labels, no custom optimizer or borrowed RNG, no persistence
  schema.
- Typed custom-kernel estimators (`Dense...`, `Structured...`) have no
  persistence schema or built-in search adapter and use the built-in
  optimizer. Structured estimators report `n_features_in_ = 0`.
- Search adapter covers dense GPR with numeric candidates only; no classifier
  or heterogeneous grids.
- Ill-posed fits (RationalQuadratic with `alpha` bounds near `1e15`,
  `DotProduct**2` with tiny noise) can end at different L-BFGS-B points than
  sklearn; posteriors agree at a common theta.
- Most kernels reject explicit-Y gradients; `PairwiseKernel` follows sklearn.
  Precomputed `diag` follows sklearn's row-wise restriction.
- Restarts require finite bounds.

## Persistence

`moxie.gaussian_process.serialization` provides `KernelSchema` and
`GaussianProcessRegressorSchema[dtype]`, used with `save_model` /
`load_model` (see [serialization](serialization.md)). Fitted and unfitted
regressors with `FminLBFGSB` or `optimizer=None` and built-in kernel trees
round-trip without refitting, including pending parameter updates and fit
warnings. Custom kernel leaves, custom optimizers and classifiers are not
supported.

## Notebooks

- [plot_compare_gpr_krr.ipynb](../notebooks/gaussian_process/plot_compare_gpr_krr.ipynb)
- [plot_gpc_iris.ipynb](../notebooks/gaussian_process/plot_gpc_iris.ipynb)
- [plot_gpc_xor.ipynb](../notebooks/gaussian_process/plot_gpc_xor.ipynb)
- [plot_gpr_co2.ipynb](../notebooks/gaussian_process/plot_gpr_co2.ipynb)
- [plot_gpr_noisy.ipynb](../notebooks/gaussian_process/plot_gpr_noisy.ipynb)
- [plot_gpr_noisy_targets.ipynb](../notebooks/gaussian_process/plot_gpr_noisy_targets.ipynb)
- [plot_gpr_on_structured_data.ipynb](../notebooks/gaussian_process/plot_gpr_on_structured_data.ipynb)
- [plot_gpr_prior_posterior.ipynb](../notebooks/gaussian_process/plot_gpr_prior_posterior.ipynb)
