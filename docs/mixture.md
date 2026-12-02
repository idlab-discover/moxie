# Mixture models (`moxie.mixture`, mirrors `sklearn.mixture`)

`GaussianMixture` and `BayesianGaussianMixture` are implemented for dense
NuMojo `NDArray[dtype]` input of shape `(n, d)` (any strides), with a
compile-time `dtype` of `DType.float32` or `DType.float64` (default). Both
support all four covariance types (`full`, `tied`, `diag`, `spherical`), all
four initializations (`kmeans`, `k-means++`, `random`, `random_from_data`),
restarts, warm starts, `max_iter=0`, prediction, responsibilities, likelihood
scores and sampling. Gaussian adds explicit initial arrays and AIC/BIC;
Bayesian adds both weight-prior types and Gaussian-Wishart priors with
data-dependent defaults. Both share one EM driver and kernel set.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `GaussianMixture` | implemented | Only `n_components` may be positional. `weights_init`, `means_init`, `precisions_init` are dtype-matched `Optional[NDArray]`. Has `bic`, `aic`. |
| `BayesianGaussianMixture` | implemented | Keyword-only. `dirichlet_process` and `dirichlet_distribution`; no `bic`/`aic` (as in sklearn). |

Methods (both): `fit`, `fit_predict`, `predict`, `predict_proba`,
`score_samples`, `score`, `sample`, `get_params`, `set_params`, `copy`,
`fit_with_rng`, `fit_predict_with_rng`, `sample_with_rng`.

Learned (both): `weights_`, `means_`, `covariances_`, `precisions_`,
`precisions_cholesky_` (layouts: full `(k,d,d)`, tied `(d,d)`, diag `(k,d)`,
spherical `(k,)`), `converged_`, `n_iter_`, `lower_bound_`,
`lower_bounds_` (`List[Float64]`), `n_features_in_`, `convergence_warning_`.
Bayesian adds `weight_concentration_prior_`, `weight_concentration_`,
`mean_precision_prior_`, `mean_precision_`, `mean_prior_`,
`degrees_of_freedom_prior_`, `degrees_of_freedom_`, `covariance_prior_`.

Native additions: `GaussianMixtureParams`, `BayesianGaussianMixtureParams`,
traits `MixtureDensity` (density, predict, probabilities, `sample`) and
`InformationCriteria` (`aic`, `bic`; Gaussian only). There is no public
`BaseMixture`.

## Usage

```mojo
from moxie.mixture import GaussianMixture, BayesianGaussianMixture

var gaussian = GaussianMixture[DType.float64](2, random_state=0)
_ = gaussian.fit(X)                    # X: NDArray[DType.float64] (n, d)
var labels = gaussian.predict(X)       # NDArray[DType.int64] (n,)
var proba = gaussian.predict_proba(X)  # (n, k)
var ll = gaussian.score(X)             # mean log-likelihood
print(gaussian.bic(X), gaussian.aic(X))

var bayesian = BayesianGaussianMixture[DType.float64](n_components=2, random_state=0)
_ = bayesian.fit(X)
```

## Differences from scikit-learn

- Labels are Int64 `NDArray`; ties go to the first component. `sample` returns
  Float64 points and Int64 labels grouped by component, for both dtypes.
- `score` is a Float64 mean even for Float32 estimators.
- Bayesian Float32 keeps all storage in Float32, so `predict_proba` and
  `score_samples` return Float32 where sklearn's mixed-precision path can give
  Float64.
- `random_state: Optional[Int]`: an integer reseeds a fresh stream per call;
  `None` leases and advances Moxie's shared process stream (overlapping leases
  raise; reseed with `moxie.utils._random.seed_global_random_state`). The
  `*_with_rng` methods borrow a caller-owned `RandomState`.
- `fit`, `fit_with_rng` and `set_params` return a mutable borrow. Learned state
  is committed only after a successful fit. `y` is accepted and ignored.
- `warm_start` (and inference on a loaded model) raises if `n_components`,
  `covariance_type` or (Bayesian) `weight_concentration_prior_type` differs
  from the fitted layout, or if the feature count changed.
- `tol`, `reg_covar` and scalar Bayesian priors must be finite (sklearn admits
  `inf`). Scalar priors are `Optional[Float64]`; `mean_prior` and
  `covariance_prior` are `Optional[NDArray[dtype]]`. A spherical
  `covariance_prior` is a shape-`(1,)` array, and tied `degrees_of_freedom_`
  has shape `(1,)`, where sklearn uses scalars.
- `weight_concentration_` is a `List` of two arrays (Dirichlet process) or one
  array (Dirichlet distribution).
- Non-convergence prints a `ConvergenceWarning` to stderr and stores it in
  `convergence_warning_`. `verbose` output matches sklearn's format; elapsed
  time uses Mojo's monotonic clock.
- `get_params` returns a typed record. Keyword `set_params` treats `None` as
  "omitted"; pass the full record to reset an optional parameter.
- Learned arrays exist (empty) before fit; inference raises a
  `NotFittedError`-prefixed `Error`.

## Known gaps and numerical limits

- No sparse input (sklearn is dense-only too), metadata routing,
  `__sklearn_tags__`, `feature_names_in_`, Array API dispatch, pickle or HTML
  repr.
- Arithmetic accumulates in Float64 and rounds to `dtype` where NumPy
  materializes arrays. Some seeded Float32 fits can follow a different (often
  permuted, equally good) trajectory than sklearn, and Bayesian Float32 can
  drift along flat directions. Float32 cannot represent very ill-conditioned
  second moments.
- KMeans initialization is a local k-means++/Lloyd port; with several
  simultaneously empty clusters the relocation order can differ from NumPy.
- Full/tied `sample` uses an SVD factor (`RandomState.multivariate_normal`);
  labels, draw consumption and Mahalanobis norms match NumPy but coordinates
  can differ by factor orientation. A failed PSD check prints a
  `RuntimeWarning` and still draws.
- Bayesian `betaln` lacks SciPy's extreme-ratio asymptotic branch, so extreme
  priors are unverified.
- Cholesky, triangular solves and eigendecomposition come from `moxie._linalg`
  (see [linalg](linalg.md)); digamma/gammaln from `moxie._special`.

## Persistence

`GaussianMixtureSchema[dtype]` and `BayesianGaussianMixtureSchema[dtype]` in
`moxie.mixture_serialization`, used with `save_model` / `load_model` (see
[serialization](serialization.md)). Fitted and unfitted models round-trip
without refitting, including pending configuration edits, convergence history
and (Bayesian) resolved priors and posteriors. Loading validates consistency
of covariances, precisions and factors (both triangles for full Gaussian
covariances) and of Bayesian weights against concentrations. Caller-owned RNG
streams are not stored.

## Notebooks

- [plot_concentration_prior.ipynb](../notebooks/mixture/plot_concentration_prior.ipynb)
- [plot_gmm_init.ipynb](../notebooks/mixture/plot_gmm_init.ipynb)
- [plot_gmm_selection.ipynb](../notebooks/mixture/plot_gmm_selection.ipynb)
