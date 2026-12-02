# Mixture models

Moxie owns `GaussianMixture` and `BayesianGaussianMixture` in
`src/moxie/mixture/`. Public imports execute the concrete estimators. Their
shared EM driver, initialization, responsibilities, precision factors and
Gaussian statistics/log densities have one implementation here.

```mojo
from moxie.mixture import GaussianMixture, BayesianGaussianMixture

var gaussian = GaussianMixture[DType.float64](2, random_state=0)
_ = gaussian.fit(X)
var labels = gaussian.predict(X)
var bayesian = BayesianGaussianMixture[DType.float64](n_components=2, random_state=0)
_ = bayesian.fit(X)
```

Both support dense Float32/Float64 NuMojo arrays, all four covariance layouts,
all four initialization methods, multiple restarts, warm starts, zero-iteration
fits, prediction, responsibilities, likelihood scores and sampling. Gaussian
also supports explicit initial arrays and AIC/BIC. Bayesian supports both weight
prior variants and data-dependent Gaussian-Wishart priors; it has no AIC/BIC.

Read the [Gaussian API](gaussian/api.md), [Bayesian API](bayesian/api.md),
[Gaussian scope](gaussian/scope.md), [Bayesian scope](bayesian/scope.md), and
[shared contracts](plumbing.md). `GaussianMixtureParams` and
`BayesianGaussianMixtureParams` are public typed configuration records. Result
types remain available as estimator associated types, including `Samples`.
Caller-owned streams use `moxie.utils._random.RandomState` with `fit_with_rng`,
`fit_predict_with_rng` and `sample_with_rng`.

## Native persistence

```mojo
from moxie.mixture_serialization import BayesianGaussianMixtureSchema, GaussianMixtureSchema
from moxie.serialization import save_model, load_model

comptime Schema = GaussianMixtureSchema[DType.float64]
save_model[Schema](gaussian, "gaussian.moxie")
var restored = load_model[Schema]("gaussian.moxie")

comptime BayesianSchema = BayesianGaussianMixtureSchema[DType.float64]
save_model[BayesianSchema](bayesian, "bayesian.moxie")
var restored_bayesian = load_model[BayesianSchema]("bayesian.moxie")
```

The [experimental native archive](../serialization.md) stores fitted or
unfitted Float32 and Float64 models. Loading requires the matching schema dtype
and reconstructs independent arrays without refitting. The archive preserves
constructor settings separately from learned state, including pending parameter
updates after fit. Both schemas store the Gaussian arrays and convergence
history and warning. The Bayesian schema also stores resolved priors, posterior
mean precision and degrees of freedom, and both layouts of posterior weight
concentration. Configuration arrays preserve logical values in C order. Fit
still validates their suitability for the training data. Both estimators
raise a native `ValueError` before inference or a warm-start fit if
`n_components` or `covariance_type` differs from the fitted layout.
`BayesianGaussianMixture` also checks `weight_concentration_prior_type`.
This explicit check is a Moxie adaptation for both live and loaded estimators.
Restore the fitted settings to reuse the state, or fit with `warm_start=False`
to learn a new layout. Caller-owned RNG streams remain with the caller.

Saving and loading check that learned covariances, precisions and precision
factors agree. For Gaussian full covariances, they also compare both triangles
because sampling uses both. Mirrored entries may differ by up to 32 storage-dtype
epsilons times the product of the corresponding feature standard deviations.
The scale is at least the smallest positive normal value of the storage dtype.
The schemas check Bayesian weights against the fitted concentrations.
Each stored weight must agree with its reconstructed weight within a relative
tolerance of 1e-6 for Float32 or 1e-12 for Float64. A reconstructed zero must
match zero. The sum of the stored weights uses the same tolerance around one.
In the Dirichlet-process layout, the first concentration array must contain
values at least one and the second must be nonincreasing. The decrease between
adjacent second concentrations must match the later first concentration minus
one, within four storage-dtype epsilons scaled by the larger of the earlier
second concentration and the later first concentration. Using the decrease
lets archives preserve a posterior carried over by a zero-iteration warm start
even if the resolved prior has changed. When the fit ran at least one EM
iteration, the final Dirichlet-process second concentration must equal the
resolved weight concentration prior rounded to the storage dtype. Each
Dirichlet-distribution concentration must be at least that rounded prior.
Posterior mean precision and degrees of freedom must also be at least their
respective rounded priors after an EM iteration. Subtracting the corresponding
priors must recover the same effective sample count from the first weight
concentration, mean precision and degrees of freedom for each component.
The first weight concentration uses one as its prior in the Dirichlet-process
layout. Tied degrees of freedom use the average count across components.
The comparison allows four storage-dtype epsilons scaled by the largest prior
or posterior being compared, with an additional Float64 summation allowance
for tied degrees of freedom.
A zero-iteration warm start can retain posterior arrays from an earlier
fit with different priors. For a zero-iteration fit, archives compare component
differences in mean precision with differences in the first weight concentration
array and, for full, diagonal, and spherical covariances, in degrees of freedom.
These differences cancel the prior in each array. For each pair of arrays,
the component whose larger stored value is smallest serves as the reference.
This keeps a large component from setting the tolerance for comparisons
between smaller components. Each comparison allows four storage-dtype
epsilons scaled by the largest of the four stored values being compared.
Tied covariances store a single degrees-of-freedom value.
For a zero-iteration Dirichlet-process fit, the first concentration minus one
also gives an absolute count. The mean precision must be at least this count,
and the degrees of freedom must be at least the count plus the number of
features minus one. For tied covariances the degrees-of-freedom check uses the
average count. These lower bounds allow four storage-dtype epsilons scaled by
the larger of the posterior and one plus the count used in the comparison,
with a Float64 summation allowance for tied degrees of freedom.
For a zero-iteration Dirichlet-distribution fit with tied covariance, the
smallest entry in each of the concentration and mean precision arrays bounds
its old prior from above, up to storage rounding. The average excess over each
array's minimum gives a lower bound on the effective count per component. The
tied degrees of freedom must be at least the number of features minus one plus
each count bound. This also checks models whose large weight prior rounds
distinct counts to the same concentration. Each comparison scales four
storage-dtype epsilons and the Float64 summation allowance by the larger of
that array's maximum and the tied degrees of freedom.
Fitted full and tied covariance priors must be positive semidefinite within a
rounding tolerance.
The check scales the lower triangle by its largest absolute entry and adds
four storage-dtype epsilons per feature to the diagonal before Cholesky
factorization. Singular empirical priors can round-trip.
A failed consistency check raises before opening the destination
file for writing. Unfitted archives omit learned arrays, so saving an unfitted
model requires those arrays to retain their constructor shape of `(0,)`.
Empty configuration arrays preserve their supplied shapes when NuMojo can
represent the element count and C-order strides. Both saving and loading
reject shapes whose metadata products would overflow.

## Validation

From Moxie, run `pixi run mixture-build`, `pixi run mixture-test`, and
`pixi run mixture-parity`. Root `build`, `test`, and `parity` include these
sources and checks. Compiler flags are `-O3 --fp-mode=contract=off`; the lock
retains Mojo 1.0.0 and MAX 26.5.0. Python, NumPy, SciPy and sklearn are validation
and tooling dependencies only.

For archive parity, run the corresponding command after building:

```sh
MOXIE_GAUSSIAN_ROUNDTRIP=1 pixi run python tests/mixture/gaussian/parity.py
MOXIE_BAYESIAN_ROUNDTRIP=1 pixi run python tests/mixture/bayesian/parity.py
```

Each runner saves and restores every successful fit in memory before inference
or a subsequent warm start. The family tests also exercise file round trips
and invalid archives.

Tests cover the original family contracts and both child suites, concrete public
imports with generic fluent dispatch, independent fitted copies, two isolated
consumer assemblies, numerical ownership, missing-source/export conflicts,
Gaussian-only information criteria and executable examples. Examples are
`examples/gaussian_mixture.mojo` and `examples/bayesian_mixture.mojo`.

Parity executes the local sklearn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b` and verifies the support wheel's
KMeans sources against that checkout. Reports, including exception cases and
reference lower bounds, are written separately to
`builds/mixture/gaussian/parity/report.json` and
`builds/mixture/bayesian/parity/report.json`. The existing comparison tolerances,
reduction order, random traversal and special functions are preserved.
Gaussian's Float32 ill-conditioned dataset remains excluded because its second
moments cannot represent the small variances. Divergent and drifting Float32
trajectories are reported separately from strict comparison passes.
`tests/mixture/known_float32_exceptions.json` restricts exceptions to the cases
observed before relocation; new exceptional cases fail the parity command.

Side-by-side notebooks replay `plot_gmm_init`, `plot_concentration_prior` and
`plot_gmm_selection` against the pinned reference. Run the search notebook with
`pixi run -e notebooks notebooks notebooks/mixture/plot_gmm_selection.ipynb`.
The Gaussian mixture searches use a `Variant[Int, String]` grid and call `fit(X)`.
`DenseUnsupervisedSearchAdapter` supplies five unshuffled folds and uses
the estimator's mean log-likelihood score by default. For negative BIC,
pass `scoring=gmm_bic_score` and call `fit(X)`. The noncapturing function
takes the fitted estimator and the rows to score and returns a Float64.
The notebook compares fold scores, rankings and held-out scores after
refitting. To store a splitter, specialize
the search as `GridSearchCV[Adapter, CV=KFold]` and pass `cv=KFold(...)` to its
constructor.
The notebook stores a seeded, shuffled four-fold splitter and overrides it
for one fit with `search.fit(X, cv=KFold(n_splits=5))`. The next plain
fit uses the stored splitter. An unfitted clone keeps the splitter configuration
and generates fresh folds when fitted on a smaller batch. Rounding can give the
one-component full and tied covariance candidates adjacent ranks or a shared
rank. The notebook compares all other ranks exactly.

Use `ErrorPolicy(True, 0)` to raise on a failed fold or
`ErrorPolicy(False, fallback)` to record a score for failed folds.
With `return_train_score=True`, the fallback fills both the train and test
scores for a failed fit. The notebook checks an uneven split where a mixture
has enough training rows to fit in only one fold. Moxie exposes the failed
folds through `cv_results_().status` in candidate and fold order.
If every fit fails, the search raises even with a numeric fallback.

To evaluate mean log likelihood and negative BIC in the same search, pass
the typed list `[Scorer(), Scorer(gmm_bic_score)]` with its `metric_names`,
where `Scorer` is `Adapter.Scorer`.
With `refit="negative_bic"`, `score` returns negative BIC on the selected
estimator. Use `score_metric("likelihood", ...)`
to evaluate that same estimator's mean log likelihood. The notebook uses a
grid where the two metrics select different candidates to check named refitting.

To constrain the final choice while evaluating the full grid, pass a
`SearchRefitPolicy` to `GridSearchCV`. The notebook uses the negative-BIC
ranks to choose the best spherical candidate, then compares the refitted
model with scikit-learn's callable `refit`. A custom policy reports the
selected index and parameters. Request either held-out metric explicitly
with `score_metric`. Both implementations omit `best_score_` for a custom
refit policy.

Set `refit=False` to evaluate candidates without fitting a final mixture on
all rows. A single-metric search still reports `best_index_()`,
`best_score_()` and `best_params_()`. The notebook uses those parameters to fit
a separate Gaussian mixture and checks its held-out predictions and BIC. A
multi-metric search with refitting disabled reports per-metric scores and
ranks in `cv_results_()` and leaves the choice of candidate to the caller.
Moxie raises when callers request an unavailable best result or call an
inference method that requires a fitted winner. Scikit-learn hides the
unavailable attributes and prediction methods and raises on `score(...)`.

To evaluate a fixed number of configurations, pass the same typed grid as a
`ParameterGrid[GridValue]` to `RandomizedSearchCV`. The notebook reuses the
negative-BIC scorer and its adapter with `n_iter=6` and `random_state=42`.
It checks candidate order, fold scores and predictions on held-out rows
after refitting. The search seed controls candidate sampling. The mixture's
own seed controls initialization.

The notebook compares `make_pipeline(StandardScaler(), mixture)` with the
equivalent pinned scikit-learn pipelines for both Gaussian and Bayesian
mixtures in Float32 and Float64. It checks held-out labels, component
probabilities and log likelihoods through `predict`, `predict_proba`,
`score_samples` and `score`. With Float32 inputs, Moxie's Bayesian mixture
returns Float32 probabilities and per-sample log likelihoods. The pinned
reference returns Float64 for those arrays. Both Moxie mixtures return a
Float64 mean log likelihood from `score`. Use
`clone(pipe)` for an unfitted copy and update the nested estimator record
through `pipe.get_params()` and `pipe.set_params(params)`. Both mixtures expose
their training labels through the shared `FitPredictor` trait, so
`pipe.fit_predict(X)` can fit the updated pipeline and return its labels.

To tune a scaled Gaussian mixture by mean log likelihood, pass the whole
pipeline to `GridSearchCV` with `DenseUnsupervisedSearchAdapter`. Each fold fits
the scaler and mixture on its training rows. The grid applier updates the
pipeline's nested mixture parameters. The notebook compares the fold scores
and checks the refitted scaler and the search's predictions, probabilities,
and score on held-out data.

Use `cross_val_score(refitted, X)` to evaluate the selected pipeline's mean
log likelihood with fresh fits and no target argument. The notebook checks
that the default five Float64 fold scores reproduce the winning candidate's
scores and compares an explicit seeded, shuffled splitter with scikit-learn.

The scaled search also compares candidates by negative BIC using the
shared dense adapter and a noncapturing function passed as
`scoring=scaled_bic_score[dtype]`. The function transforms validation rows
with the fitted scaler and calls the fitted mixture's `bic`.
Set `return_train_score=True` to inspect negative BIC on
each training fold as well as on each validation fold. The notebook also
checks the mean and standard deviation of the training scores. After
refitting, `search.score` reports negative BIC on the held-out rows in the
refitted scaler's feature space. `search.score_samples` returns the refitted
pipeline's per-row log likelihoods.
The same BIC grid runs in Float32 and Float64. Search score tables use Float64
for either input dtype. The refitted Float32 pipeline returns Float32
probabilities and per-row log likelihoods.

Use `cross_val_score(refitted, X, scoring=scaled_bic_score[dtype])` to
evaluate the selected configuration with fresh fits and no target argument.
Pass a noncapturing Mojo function that takes the fitted pipeline and validation
array and returns Float64. The notebook passes the same BIC function used by
grid search directly to cross-validation. It compares fold scores
with scikit-learn on Float32 and Float64 inputs for the default and seeded
shuffled splitters. The default scores exactly reproduce the winning grid-search
row within each implementation.

Use `cross_validate(refitted, X, scoring=scaled_bic_score[dtype], cv=splitter)`
to inspect the same target-free evaluation. Set `return_train_score=True`,
`return_estimator=True` and `return_indices=True` to obtain both scores, the
fitted pipeline for each fold and its train and test row indices. Moxie's score
tables have shape `(1, n_splits, 1)` for one configuration and one metric.
The notebook checks shuffled fold scores and row order against scikit-learn
and compares the fitted scaler means to verify fold-local preprocessing.

The same shared adapter tunes `BayesianGaussianMixture` by held-out mean log
likelihood. A `Variant[Float64, String]` grid carries the concentration and
prior family. The notebook checks the scores and ranks for Dirichlet process
and Dirichlet distribution candidates, the selected prior and refitted
component weights, and the search's predictions and scores on held-out rows.

Benchmark tooling remains at `tests/mixture/{gaussian,bayesian}/benchmark.py`;
run with `pixi run python` after building. It writes under `benchmarks/mixture/`.
No performance claim follows from the migration checks.

## Numerical ownership and consumer migration

`DEPENDENCIES.json` reads the tested numerical sources live from
`../.worktrees/mojo-linalg-mixture`, branch `feat/mixture-digamma`, whose migration
baseline is `314f0b1`. This is provenance, not a source pin. The assembler maps
the needed factorization closure and `special_gamma` into
`moxie._linalg`. Source files remain owned by the numerical checkout;
Moxie does not vendor them. The ownership check verifies their assembled bytes.

Moxie's existing `moxie._linalg` namespace still comes from the covariance
worktree. Its Cholesky and indefinite-factor logarithms differ from mixture's
version. The private namespace prevents collisions or silent substitution.
Shared `RandomState` sampling continues using the existing `moxie._linalg` SVD.
At migration, its `svd`, `_spectral` and `_storage` files are byte-identical to
the mixture checkout, preserving that tested sampling implementation.
Mixture imports Cholesky, triangular solve, symmetric eigendecomposition and
`NumericalError`; Bayesian additionally uses digamma, gammaln and betaln.
Numax does not replace these kernels during this migration. Local k-means++ and
Lloyd initialization remain in `_kmeans_init`; there is no cluster dependency.

External manifests should consume Moxie's current root manifest and source
paths. Remove `mixture`, `mixture-gaussian` and `mixture-bayesian` projects that
point to the old sibling and use Moxie's public exports. Preserve the explicit
`mixture-linalg` contribution. `_api` and `_api_types` were scaffold declarations
and are not part of the implemented package. No active Moxie path needs the
retired sibling. Shared framework, dense storage and RNG continue to come from
their existing owners.

Python reflection, metadata routing, pandas output, feature names, pickling,
array-API dispatch, sparse inputs and other exclusions in the estimator guides
remain unsupported. Sample points are Float64 for both estimator dtypes, as in sklearn (NumPy
promotes the float32 means with its float64 normal draws).
`verbose` follows sklearn's message layout and iteration intervals.
At `verbose >= 2`, elapsed time, objective change and lower bound use five
decimal places for finite values. Elapsed time comes from Mojo's monotonic clock.
Full/tied sample coordinates can differ from NumPy because the SVD orientation
can differ; parity checks labels, draw consumption and Mahalanobis norms.
