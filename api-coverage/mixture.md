# Mixture API coverage and tracker #24

The reference is the clean local scikit-learn checkout at
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. Its `sklearn/mixture/__init__.py`
exports `GaussianMixture` and `BayesianGaussianMixture`.
`sklearn/mixture/_base.py` owns their common methods;
`_gaussian_mixture.py` and `_bayesian_mixture.py` own their specific parameters
and learned state. The original tracker and October verification describe an
earlier surface. The source walk below starts at Moxie `1e877646`.

## Public coverage

**G** is [Gaussian source](../src/moxie/mixture/_gaussian_mixture.mojo),
[contract](../tests/mixture/gaussian/test_gaussian.mojo) and
[oracle](../tests/mixture/gaussian/parity.py).
**B** is [Bayesian source](../src/moxie/mixture/_bayesian_mixture.mojo),
[contract](../tests/mixture/bayesian/test_bayesian.mojo) and
[oracle](../tests/mixture/bayesian/parity.py).
**Both** means those two entry points. The
[public contract](../tests/mixture/test_public.mojo) uses the assembled package.
Array shapes below use `n` rows, `d` features and `k` components.

| API or parameter | Estimator | Disposition | Source and existing evidence |
| --- | --- | --- | --- |
| `GaussianMixture` | G | Implemented. Default Float64 specialization, also Float32. Only `n_components` may be positional. | [Exports](../src/moxie/mixture/__init__.mojo), G, public contract |
| `BayesianGaussianMixture` | B | Implemented. Default Float64 specialization, also Float32. Keywords only. | Exports, B, public contract |
| `n_components=1` | Both | Implemented. Positive and at most the number of training rows, with at least two rows required for fit. | Both, [input checks](../src/moxie/mixture/_contracts.mojo) |
| `covariance_type="full"` | Both | Implemented. Also `tied`, `diag`, `spherical`. | Both |
| `tol=1e-3` | Both | Adapted. Finite and nonnegative. The reference parameter validator admits positive infinity. | Both, `EMControl.validate` in input checks |
| `reg_covar=1e-6` | Both | Adapted. Finite and nonnegative, keeping nonfinite settings out of native covariance calculations. | Both, `EMControl.validate` |
| `max_iter=100` | Both | Implemented. Zero exposes initialization, with zero iterations and a negative-infinite bound. Gaussian explicit precisions can leave covariance absent and raise, as in the reference. | Both, [EM driver](../src/moxie/mixture/_em.mojo) |
| `n_init=1` | Both | Implemented. The best restart supplies learned state and history. | Both, EM driver |
| `init_params="kmeans"` | Both | Implemented. Also `k-means++`, `random`, `random_from_data`. Several simultaneous empty clusters can produce a different relocation order because native Lloyd lacks NumPy's `argpartition` ordering. | Both, [initialization](../src/moxie/mixture/_initialization.mojo), [Lloyd](../src/moxie/mixture/_kmeans_init.mojo), [kernels contract](../tests/mixture/gaussian/test_kernels.mojo) |
| `random_state=None` | Both | Partial. Optional integer with fresh seeded stream per call. Borrow a mutable stream through the RNG methods. The inherited `None` path creates an entropy-seeded stream on each call, so it misses the process-default stream semantics. | Both, [shared RNG contract](../shared/random/docs/random.md) |
| `warm_start=False` | Both | Adapted. Reuses fitted state and one restart. Explicitly rejects a changed fitted layout (`n_components`, covariance type and, for B, weight prior family) or feature count. Ordinary fit can learn a different layout. | Both, G and B archive contracts below |
| `verbose=0` | Both | Implemented. Same messages and decimal format, with native elapsed-time measurements. | EM driver, [verbose oracle](../tests/mixture/verbose_parity.py) |
| `verbose_interval=10` | Both | Implemented. Positive cadence. | EM driver, verbose oracle |
| `weights_init=None` | G | Adapted. Optional dtype-matched `NDArray` of shape `(k,)`, checked for range and normalization. | G |
| `means_init=None` | G | Adapted. Optional dtype-matched `NDArray` of shape `(k,d)`. | G |
| `precisions_init=None` | G | Adapted. Optional dtype-matched `NDArray` in the selected covariance layout, with positive precision validation. | G, kernels contract |
| `weight_concentration_prior_type="dirichlet_process"` | B | Implemented. Also `dirichlet_distribution`. | B |
| `weight_concentration_prior=None` | B | Adapted. Finite positive Float64 when supplied. Defaults to `1/k`. | B |
| `mean_precision_prior=None` | B | Adapted. Finite positive Float64 when supplied. Defaults to 1. | B |
| `mean_prior=None` | B | Adapted. Optional dtype-matched `(d,)` array. Defaults to the data mean. | B |
| `degrees_of_freedom_prior=None` | B | Adapted. Finite Float64 greater than `d-1` when supplied. Defaults to `d`. | B |
| `covariance_prior=None` | B | Adapted. Optional dtype-matched array with data-derived default. Full/tied use `(d,d)`, diag uses `(d,)`, spherical uses `(1,)` in place of a scalar. | B |
| `fit(X, y=None)` | Both | Adapted. Optional typed target is ignored. Fits in place, returns mutable borrow, and preserves fitted state if validation or training fails. | Both, public contract |
| `fit_predict(X, y=None)` | Both | Implemented. Int64 `(n,)` training labels from the final E-step. Implements `FitPredictor`. | Both |
| `predict(X)` | Both | Implemented. Int64 `(n,)` labels in input row order. | Both |
| `predict_proba(X)` | Both | G implemented. B adapted to return `(n,k)` in estimator dtype. Reference Bayesian Float32 input can produce Float64 probabilities because its fit mixes precisions. | Both, [scaled Pipeline oracle](../tests/pipeline/mixture_probability_parity.py) |
| `score_samples(X)` | Both | G implemented. B adapted to return `(n,)` in estimator dtype, with the same mixed-precision difference as probabilities. | Both, scaled Pipeline oracle |
| `score(X, y=None)` | Both | Adapted. Float64 mean of sample scores, including for Float32 specialization. | Both |
| `sample(n_samples=1)` | Both | Adapted. Float64 `(n,d)` samples and Int64 `(n,)` labels in component order. Full/tied draws can differ in coordinates because the native and NumPy SVD factors may have different orientations. Oracle tests labels and geometry and checks warn-and-draw on invalid full/tied covariance. | Both, G's `sample_gaussian_mixture`, [sampling oracle](../tests/mixture/sampling_warning_parity.py) |
| `bic(X)` | G | Implemented for valid inputs. Pending validation-order check for rank-zero input because it reads the row count before scoring. | G |
| `aic(X)` | G | Implemented for valid inputs. Same validation-order issue as BIC. | G |
| `get_params(deep=True)` | Both | Adapted. Owned typed configuration record. These estimators have no nested parameters. | Both |
| `set_params` | Both | Adapted. Fluent typed record and keyword partial update. Reset optional fields to `None` through the record. The keyword overload uses `None` to represent omission. | Both, public contract |
| `clone`, `__sklearn_clone__` | Both | Adapted. Shared `moxie.base.clone` copies configuration into an unfitted estimator. Native `.copy()` retains fitted state with independent storage. | Both, public contract |
| Fitted-state query | Both | Adapted. Native `__sklearn_is_fitted__`; inference checks fitted status and raises a Mojo `Error` with a `NotFittedError` prefix. Learned fields exist before fit as native defaults. | Both |
| `get_metadata_routing()` | Both | Unsupported. Fit and score accept an ignored target and expose no routable mixture metadata. Python routing objects need a binding or shared equivalent. | [Shared contract](../docs/interfaces.md), G and B method signatures |
| `__sklearn_tags__` and array API dispatch | Both | Unsupported. The package uses static traits and dense NuMojo, with no Python tag object or foreign-array dispatch. | Shared contract, [traits](../src/moxie/mixture/_base.mojo) |
| `weights_` | Both | Implemented. `(k,)` weights. B exposes normalized posterior weights. | Both |
| `means_` | Both | Implemented. `(k,d)`. | Both |
| `covariances_` | Both | G implemented, B adapted to estimator dtype. Full `(k,d,d)`, tied `(d,d)`, diag `(k,d)`, spherical `(k,)`. | Both |
| `precisions_` | Both | G implemented, B adapted to estimator dtype. Covariance layout. | Both |
| `precisions_cholesky_` | Both | G implemented, B adapted to estimator dtype. Covariance layout. | Both |
| `converged_` | Both | Implemented. Indicates convergence of the selected restart. | Both, EM driver |
| `n_iter_` | Both | Implemented. Iterations of the selected restart. | Both, EM driver |
| `lower_bound_` | Both | Implemented with native Float64 scalar. Gaussian fit objective and Bayesian variational bound have separate implementations. | Both, EM driver |
| `lower_bounds_` | Both | Adapted. `List[Float64]` with the selected restart's per-iteration history. | Both, EM driver |
| `n_features_in_` | Both | Implemented. Records the successful fit's feature count. | Both |
| `feature_names_in_` | Both | Unsupported. Dense `NDArray` carries no feature labels. A labeled fit contract and name validation would be needed. | Shared contract, Both |
| `weight_concentration_prior_` | B | Implemented. Resolved scalar prior. | B |
| `weight_concentration_` | B | Adapted. List containing two `(k,)` arrays for Dirichlet process or one for Dirichlet distribution. | B |
| `mean_precision_prior_` | B | Implemented. Resolved scalar prior. | B |
| `mean_precision_` | B | Implemented. `(k,)` posterior. | B |
| `mean_prior_` | B | Implemented. `(d,)` resolved prior in estimator dtype. | B |
| `degrees_of_freedom_prior_` | B | Implemented. Resolved scalar prior. | B |
| `degrees_of_freedom_` | B | Adapted. `(k,)` posterior or a `(1,)` tied array in place of a scalar. | B |
| `covariance_prior_` | B | Adapted. Resolved prior follows the shape and dtype of the native input contract, including spherical `(1,)`. | B |
| Python persistence | Both | Unsupported. Pickle requires Python binding work. Typed native archives are available as described below. | [Serialization contract](../docs/serialization.md) |
| Sparse fit and inference | Both | Outside the reference surface. Pinned scikit-learn validates dense inputs. | Reference `_base.py`, input checks |
| Bayesian information criteria | B | Outside the reference surface. Only G provides BIC and AIC. | [Compile rejection](../tests/mixture/compile_fail/bayesian_information_criteria.mojo) |

| Moxie-specific API | Coverage | Source and existing evidence |
| --- | --- | --- |
| `GaussianMixtureParams`, `BayesianGaussianMixtureParams` | Typed records for constructor configuration. | Exports, Both |
| `MixtureDensity`, `InformationCriteria` | Public traits for density/prediction/probability/sampling and Gaussian information criteria respectively. The abstract reference base is private. | Traits, public contract, [private-base rejection](../tests/mixture/compile_fail/private_base.mojo) |
| `fit_with_rng`, `fit_predict_with_rng`, `sample_with_rng` | Borrow and advance caller-owned `moxie._random.RandomState`. The caller owns stream lifetime and state. | Both, [shared-stream notebook](../notebooks/mixture/plot_gmm_init.ipynb) |
| `convergence_warning_` | Records the latest successful fit's warning as a string and logs to stderr when EM fails to converge. Python warning filters and shared typed warning records are unavailable through this field. | EM driver, Both |
| `GaussianMixtureSchema`, `BayesianGaussianMixtureSchema` | Experimental typed save/load. Reconstructs fitted and unfitted state without refit and preserves pending configuration edits. Archived state includes validation of array layouts and consistency. | [Schemas](../src/moxie/mixture_serialization.mojo), [Gaussian archive contract](../tests/mixture/test_serialization.mojo), [Bayesian archive contract](../tests/mixture/bayesian/test_serialization.mojo) |

## Tracker part disposition

| #24 part | Disposition and evidence | Follow-up |
| --- | --- | --- |
| 1. Terminal mixture in Pipeline | Integrated. [Factory overload](../src/moxie/_pipeline_api.mojo) selects `UnsupervisedPipeline`; [implementation](../src/moxie/_pipeline_sequential.mojo) forwards fit, predict, probabilities, score samples, score and conditional fit-predict. [Scaled contract](../tests/pipeline/test_pipeline_mixture_probability.mojo) and its oracle cover both estimators and both dtypes. The [selection notebook](../notebooks/mixture/plot_gmm_selection.ipynb) covers the working Pipeline, clone and typed nested updates. The original expect-fail cell is historical. | Keep the notebook's coverage of scoring and training labels alongside the focused probability oracle. |
| 2. Search adapters and ignored target | Integrated. [Dense unsupervised search](../families/model_selection/algorithms/search/src/moxie/model_selection/_search.mojo), used by both search classes, supplies dense row selection and default likelihood scoring. Public callers use `fit(X)`, a typed `Variant` grid, a parameter applier and optional noncapturing BIC callable. The selection notebook covers GridSearchCV, RandomizedSearchCV, likelihood and BIC, scaled search/CV, and Bayesian prior selection. The metric axis and typed applier remain intentional. | Use the notebook as the runnable example. Full notebook execution is outside the focused contract run, so its search comparisons are delivery evidence here. |
| 3. Family build | The compatible precompiled Snappy artifact is in the root manifest. This replaces the incompatible live source historically cited as the blocker. The observed root-wide acceptance scope belongs to #20 part 1. | Record the current family-scoped outcome below. Root-wide tests and Mojo 1.2 codec support require evidence from their respective owners. |
| 4. Verbose level 2 formatting | Integrated in `922ce5b1`. The EM driver uses [shared fixed formatting](../src/moxie/utils/_format.mojo). The verbose oracle compares stdout byte-for-byte, with elapsed values masked only after validating their fixed-decimal form. | Keep the oracle for levels 0 through 3, zero iterations and changed intervals. |
| 5. Persistence | Integrated. Both schemas and malformed-archive tests exist in current source. Delivery `487cc303` also validates both triangles of full Gaussian archive covariances. | Retain focused archive contracts and opt-in refit-free archive parity. Caller-owned RNG streams stay external to archives. |
| 6. Cross-family adaptations | Documented above. Python object identity, reflection, metadata routing, named columns and array API dispatch require corresponding shared contracts or bindings. | If those surfaces land, add concrete mixture tests for names, accepted container types and routing. No mixture-specific metadata request is pending. |

## Known issues and follow-ups

- [Known Float32 cases](../tests/mixture/known_float32_exceptions.json) allow three Gaussian divergences and six Bayesian drifts. Gaussian seeded trajectories can diverge after rounding at near-symmetric responsibilities or single-row initialization. Bayesian storage rounds more frequently than the mixed-precision oracle. Follow up with per-iteration comparisons for the named cases and a dtype decision before removing any exception. Gaussian's Float32 ill-conditioned fixture is excluded because second-moment rounding loses its small variances. Test a representable edge fixture separately.
- [Gaussian scope](../docs/mixture/gaussian/scope.md) and [Bayesian scope](../docs/mixture/bayesian/scope.md) explain the regular and near-singular tolerances. Full/tied sampling uses an SVD factor whose orientation is implementation-dependent. Exact coordinate replay would require matching the reference factorization convention and adding cross-case replay tests. Bayesian `betaln` lacks SciPy's extreme-ratio asymptotic branch. Add explicit extreme-prior fixtures before claiming this range.
- Route unseeded fit and sample through the shared RNG lease to match the pinned default-stream behavior, with a reproducible continuation test and explicit-seed isolation. Validate AIC and BIC through normal inference before inspecting row count. The typed Params record gives callers a working reset path for optional values pending a keyword update type that distinguishes omission from explicit `None`.

## Evidence and administrative disposition

The October report and delivery reports `24-001` through `24-056` are historical
evidence. The reports point to the source/tests above. Their `partial` or
`waiting` statuses predate later integrations. Historical notebook outputs
cover initialization, prior selection and selection/composition. The October
selection notebook's Pipeline-gap finding was superseded by the working
unsupervised overload and regression tests.

The interrupted `moxie-ticket-24` checkout was clean at `487cc303`.
That commit is an ancestor of this checkout and the local `origin/main`
ref. Comparison of mixture source, documentation, tests and notebooks
showed no unique changes to salvage. The supplied list of open implementation
PRs is empty. Tracker #24 can be closed administratively after the scoped
results and remaining follow-ups are recorded.

At this source audit, the local oracle revision and clean status were verified.
The scoped locked-toolchain build, contracts and parity are running. The
historical parity totals were 221 Gaussian numerical passes plus 16 error
cases and three Float32 exceptions, and 234 Bayesian numerical passes
plus 20 error cases and six Float32 exceptions.
