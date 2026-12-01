# Gaussian process API coverage

Reviewed for tracking PR #25 against Moxie main `7e329b3b` and the clean local
scikit-learn checkout at `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
The oracle is `sklearn/gaussian_process/{__init__,_gpr,_gpc,kernels}.py`,
`sklearn/gaussian_process/tests/{test_gpr,test_gpc,test_kernels}.py`, and the
inherited estimator methods in `sklearn/base.py` and
`sklearn/utils/_metadata_requests.py`. The current
[`DEPENDENCIES.json`](../DEPENDENCIES.json) assembles the integrated
[`src/moxie/gaussian_process`](../src/moxie/gaussian_process) sources. The
[family guides](../docs/gaussian_process/README.md) describe native use.

## Source and test key

| Key | Implementation | Native and oracle evidence |
| --- | --- | --- |
| R | [`src/moxie/gaussian_process/_gpr.mojo`](../src/moxie/gaussian_process/_gpr.mojo) | [`tests/gaussian_process/regression/contracts.mojo`](../tests/gaussian_process/regression/contracts.mojo), [`gpr_driver.mojo`](../tests/gaussian_process/regression/gpr_driver.mojo), [`parity.py`](../tests/gaussian_process/regression/parity.py) |
| C | [`src/moxie/gaussian_process/_gpc.mojo`](../src/moxie/gaussian_process/_gpc.mojo), [`_laplace.mojo`](../src/moxie/gaussian_process/_laplace.mojo) | [`tests/gaussian_process/classification/contracts.mojo`](../tests/gaussian_process/classification/contracts.mojo), [`gpc_driver.mojo`](../tests/gaussian_process/classification/gpc_driver.mojo), [`parity.py`](../tests/gaussian_process/classification/parity.py) |
| K | [`src/moxie/gaussian_process/kernels.mojo`](../src/moxie/gaussian_process/kernels.mojo), [`_kernel_math.mojo`](../src/moxie/gaussian_process/_kernel_math.mojo) | [`tests/gaussian_process/kernels/contracts.mojo`](../tests/gaussian_process/kernels/contracts.mojo), [`kernel_driver.mojo`](../tests/gaussian_process/kernels/kernel_driver.mojo), [`parity.py`](../tests/gaussian_process/kernels/parity.py) |
| P | K, also [`_plumbing.mojo`](../src/moxie/gaussian_process/_plumbing.mojo) for input validation | [`tests/gaussian_process/kernels/pairwise_driver.mojo`](../tests/gaussian_process/kernels/pairwise_driver.mojo), [`pairwise_parity.py`](../tests/gaussian_process/kernels/pairwise_parity.py) |
| S | R, C, [`src/moxie/gaussian_process/_plumbing.mojo`](../src/moxie/gaussian_process/_plumbing.mojo) | [`tests/gaussian_process/regression/structured.mojo`](../tests/gaussian_process/regression/structured.mojo), [`structured_parity.py`](../tests/gaussian_process/regression/structured_parity.py) |
| V | K, R, [`src/moxie/_kernel_ridge/_gp_kernel.mojo`](../src/moxie/_kernel_ridge/_gp_kernel.mojo) | [`tests/gaussian_process/regression/vector_kernel.mojo`](../tests/gaussian_process/regression/vector_kernel.mojo), [`vector_kernel_parity.py`](../tests/gaussian_process/regression/vector_kernel_parity.py) |
| G | [`src/moxie/gaussian_process/_search.mojo`](../src/moxie/gaussian_process/_search.mojo) | [`tests/gaussian_process/regression/search_driver.mojo`](../tests/gaussian_process/regression/search_driver.mojo), [`search_parity.py`](../tests/gaussian_process/regression/search_parity.py) |
| F | [`src/moxie/gaussian_process/serialization.mojo`](../src/moxie/gaussian_process/serialization.mojo) | [`tests/gaussian_process/regression/serialization.mojo`](../tests/gaussian_process/regression/serialization.mojo) |
| A | [`src/moxie/gaussian_process/_algebra.mojo`](../src/moxie/gaussian_process/_algebra.mojo), [`_optimization.mojo`](../src/moxie/gaussian_process/_optimization.mojo) | [`tests/gaussian_process/kernels/algebra.mojo`](../tests/gaussian_process/kernels/algebra.mojo) |
| T | [`src/moxie/gaussian_process/_base.mojo`](../src/moxie/gaussian_process/_base.mojo), S | [`tests/gaussian_process/test_family.mojo`](../tests/gaussian_process/test_family.mojo), [`test_plumbing.mojo`](../tests/gaussian_process/test_plumbing.mojo), [`negative/`](../tests/gaussian_process/negative) |

“Covered” refers to the supported inputs and referenced fixtures. “Adapted”
means the functionality has a native API with the stated difference. “Partial”
or “unsupported” gives the missing behavior and the follow-up.

## Estimators and methods

| Public API | Coverage and Mojo differences | Evidence |
| --- | --- | --- |
| `GaussianProcessRegressor` | Adapted. Dense Float64 through `GaussianProcessRegressor` and Float32 through `GenericGaussianProcessRegressor[DType.float32]`, with Float64 arithmetic and vector/column/multi-target responses. With no kernel, the prior uses fixed unit Constant × RBF and fit uses that composition with optimizable bounds. Python array-like ingestion is outside the native dense array contract. | R, A |
| GPR `alpha` | Covered. Scalar or typed Float64 list; one element broadcasts, otherwise length must match training rows. | R |
| GPR `optimizer`, `n_restarts_optimizer` | Adapted. `FminLBFGSB` by default, `None` skips optimization; native `GPROptimizer` replaces Python callables. Restarts require finite bounds. | R, A |
| GPR `normalize_y`, `n_targets` | Covered. Population scaling with zero-scale guard. Target count controls prior replication and must agree with training shape. | R |
| Both `copy_X_train` | Partial. Both settings retain owned training data under immutable fit borrows. Preserve snapshots unless a separate lifetime-safe mutable input API is designed. | R, C, S, T |
| GPR `random_state` | Adapted. Integer, shared default for `None`, or mutable borrowed `RandomState` on fit and sampling overloads. | R, A |
| GPR `fit` | Covered for dense inputs. Fluent mutable borrow; successful refit replaces learned state; validates dimensions, values, and alpha. | R |
| GPR `predict` | Adapted. Prior before fit and posterior after fit. Inference with uncertainty returns a `PredictionResult`; std and cov are mutually exclusive. Multi-target single-query prior mean squeezes to `(t,)`. Single-target prior deliberately keeps `(1,)` on a singleton query because native results use array axes. | R |
| GPR `sample_y` | Adapted. Default integer zero, explicit `None` uses the shared stream. Samples retain query/target/sample axes. The native singleton prior remains sampleable. The pinned implementation raises on one query because the squeezed mean is scalar for one target and the covariance passed to NumPy is 3-D for multiple targets. Slightly indefinite covariance emits a warning and draws. SVD sign differences can change individual draws; parity checks whitened norms. | R, `test_sample_y_warns_on_indefinite_posterior` |
| GPR `log_marginal_likelihood` | Adapted. Cached value or evaluation at supplied theta with optional analytic gradient in `LikelihoodResult`. `clone_kernel=False` updates learned theta while keeping cached posterior quantities. | R |
| GPR `score` | Covered. Uniform-average R² with optional weights. | R |
| GPR `X_train_`, `y_train_`, `L_`, `alpha_` | Adapted. Public owned native arrays. Dense X retains its input dtype; widened target and derived arrays are Float64. | R, F |
| GPR `kernel_`, `log_marginal_likelihood_value_`, `n_features_in_` | Covered for dense models. The typed structured path uses zero for the feature count. | R, S, F |
| `GaussianProcessClassifier` | Partial. Dense binary Laplace GP with OvR and OvO via family-owned fitted components, fixed default kernel, Float64 posterior. Typed Boolean, Int32, Int64, or integral-valued Float32/Float64 labels preserve sorted class order. String labels need a classifier target adapter over the shared `StringTarget`, with output and class-order tests. Python object labels need binding-level support. | C |
| GPC `optimizer`, `n_restarts_optimizer`, `random_state` | Partial. Built-in L-BFGS-B or `None`; integer seed or shared default stream. No classifier optimizer trait or borrowed RNG overload. Add those with pinned restart and warm-mode fixtures if needed. | C, A |
| GPC `max_iter_predict`, `warm_start` | Covered for tested binary paths. Warm mode is reused within a fit and during likelihood evaluation; public refit builds fresh components. | C |
| GPC `multi_class`, `n_jobs` | Adapted. Both strategies use one component for two classes, serial fitting for every `n_jobs` value, and reject zero for multiclass. Scheduling and joblib semantics have no native GP equivalent. | C |
| GPC `fit`, `predict` | Covered for tested numeric labels. Binary uses posterior sign; OvR compares positive probabilities; OvO combines votes and confidence. Fit is fluent and inference requires a successful fit. | C, S |
| GPC `predict_proba` | Adapted. Binary and multiclass OvR produce Float64 probabilities. Multiclass OvO raises, as in sklearn. The fitted strategy remains active until refit. At zero latent variance Mojo takes the finite limit. The native availability query below reports the fitted strategy. | C, S |
| GPC `has_predict_proba` | Native shared trait. False for fitted multiclass OvO, true for fitted binary and OvR. Before fit, the query returns true only for OvR because generic consumers can choose a response before the class count is known. A binary OvO fit enables the query. Pending parameter changes take effect after successful refit. | C |
| GPC `score` | Covered. Accuracy and optional Float64 sample weights. | C |
| GPC `log_marginal_likelihood` | Adapted. Cached value, analytic binary gradient, shared or per-component theta for multiclass, including per-pair blocks for OvO. This corrects the pinned reference's per-class block check for OvO with four or more classes. Multiclass gradients raise as in sklearn. | C, S |
| GPC `latent_mean_and_variance` | Covered for binary, using `LatentMoments`; multiclass raises as in sklearn. | C, S |
| GPC `classes_`, `n_classes_`, `kernel_`, `base_estimator_`, `log_marginal_likelihood_value_`, `n_features_in_` | Adapted. Methods return fitted metadata or independent snapshots, with `n_features_in_` a field. Dense multiclass kernel is a `CompoundKernel`; structured kernel metadata is an ordered typed list. The component collection exposes `estimators_`. `get_classes()` supports native composition, including [pipeline contracts](../tests/pipeline/test_gaussian_process_classes.mojo) and [pipeline parity](../tests/pipeline/gaussian_process_classes_parity.py). | C, S |
| Both `get_params`, `set_params`, clone | Adapted. Typed records, keyword updates, typed inner `Optional` to clear nullable fields. Clone carries configuration and ordinary value copy preserves fit. Dynamic heterogeneous `kernel__*` estimator-level updates require shared typed routing; numeric search already has a local adapter. | R, C, G |
| Both `feature_names_in_` | Unsupported. Dense inputs carry no column names. A typed named-table adapter with fitted name/order validation is the prerequisite. | [Interfaces](../docs/interfaces.md) |
| Both inherited metadata routing and `set_score_request` | Unsupported in GP. Weights can be passed explicitly. Family participation in shared typed score requests would require implementing and testing the provider contract at composition entry points. Python routing and tags require bindings. | [Interfaces](../docs/interfaces.md) |
| Python pickling, dynamic reflection, full sklearn tags | Unsupported. Native structs have no Python estimator object model. The native schemas below cover a different persistence format. | F |
| Sparse array inputs | Unsupported. GP covariance and its adapters take dense NuMojo matrices or typed sample batches. A sparse kernel/input contract would need its own tests. | [Scope](../docs/gaussian_process/scope.md) |

## Kernel classes and methods

| Public API | Coverage and Mojo differences | Evidence |
| --- | --- | --- |
| `kernels` | Covered at `moxie.gaussian_process.kernels`. | K, P |
| `Hyperparameter` | Adapted to `HyperparameterSpec`. Name, raw bounds, fixed flag, and element count; value type is numeric. | K, T |
| `Kernel` | Adapted to a composable value. Native kernel extension uses `KernelContract`, either directly or via `Kernel.from_custom`. Python inheritance/reflection requires bindings. | K, S, V |
| `NormalizedKernelMixin` | Unsupported as a Python inheritance API. Built-ins implement normalized diagonals; a user kernel supplies `diag` via `KernelContract`. | K, T |
| `StationaryKernelMixin` | Unsupported as a Python inheritance API. A user kernel implements `is_stationary` via `KernelContract`. | K, T |
| `GenericKernelMixin` | Unsupported as a Python inheritance API. Use a typed structured kernel and `requires_vector_input() == False`. | S, T |
| `KernelOperator` | Adapted. `k1()` / `k2()` return child values; no Python base class. | K |
| `Sum` | Covered as a function returning `Kernel`, also `+`. | K |
| `Product` | Covered as a function returning `Kernel`, also `*`. | K |
| `Exponentiation` | Covered as a function returning `Kernel`, also `**`. Explicit Int and Float64 exponents retain distinct repr and parameter types. Arithmetic and `exponent()` use Float64. | K, F |
| `CompoundKernel` | Adapted. Stacked kernels, `kernels()`, fitted multiclass inspection, theta split per child on set/clone (the pinned setter reads absent `k1`). Nested compound operators are unsupported because stacked outputs have incompatible composition shapes. | K, C, F |
| `ConstantKernel` | Covered for dense matrices, including `hyperparameter_constant_value()`. Standalone sklearn object inputs require a typed native structured kernel. | K |
| `WhiteKernel` | Covered for dense matrices, including `hyperparameter_noise_level()`; explicit cross-covariance is zero. Standalone sklearn object inputs require a typed native structured kernel. | K |
| `RBF` | Covered for isotropic and anisotropic length scales, with `anisotropic()` and `hyperparameter_length_scale()`. | K |
| `Matern` | Covered, including general nu via native Bessel K and forward-difference gradients; uses the same named length-scale and anisotropy methods as RBF. | K, R |
| `RationalQuadratic` | Covered for scalar length scale and alpha; both named accessors. Ill-conditioned wide-alpha behavior is recorded below. | K |
| `ExpSineSquared` | Covered for scalar length scale and periodicity; both named accessors. | K |
| `DotProduct` | Covered, including `hyperparameter_sigma_0()`; Float32 inputs are widened. | K |
| `PairwiseKernel` | Partial. Dense string metrics and precomputed, numeric kwargs, `hyperparameter_gamma()`, explicit-Y gradients. Python callable metrics are excluded from the string dispatcher; custom native kernels can supply evaluation and gradients instead. Precomputed diag follows the pinned row-wise restriction, so the kernel does not imply a general precomputed fitted GP interface. | K, P |
| Kernel `__call__` and gradient, `diag` | Adapted. `kernel(X, Y)` returns covariance; `evaluate(..., eval_gradient=True)` returns covariance and optional gradient. Log derivatives, Float64 values, widened Float32. Most kernels reject explicit-Y gradients; pairwise follows the reference. | K, P |
| Kernel `theta`, `bounds`, `n_dims`, `hyperparameters`, `clone_with_theta` | Adapted to methods. `set_theta` updates values; theta and bounds are in log coordinates, metadata bounds in raw units. Named leaf properties are methods and composed lookup uses `hyperparameter(name)`. | K |
| Kernel `get_params`, `set_params` | Adapted. Ordered `KernelParams` / `ParamValue` and `set_param` allow built-in nested paths. Custom snapshots expose metadata and theta; users replace the leaf to change typed constructor parameters. | K, V |
| Kernel `is_stationary`, `requires_vector_input` | Adapted. Native methods; dense vector and typed structured dispatch use different entry points. | K, S |
| Kernel composition, equality, repr | Covered for built-ins (including numeric constants and integer powers). Custom leaf equality uses shared snapshot identity and repr uses the native type name; user-defined structural equality is outside the erased contract. | K, V, F |

## Native extensions

| Public API | Coverage and limits | Evidence |
| --- | --- | --- |
| `GenericGaussianProcessRegressor`, `DenseGaussianProcessRegressor`, `StructuredGaussianProcessRegressor` | Typed posterior engine, dense custom vector kernels, and explicit structured inputs respectively. Custom typed models have no built-in schema or search adapter because each kernel/input and parameter record can differ. Typed custom kernels use the built-in optimizer because the public custom optimizer objective is specialized to the built-in kernel type. | R, S, V |
| `StructuredGaussianProcessClassifier` | Native `List[Sample]` and explicit non-vector kernel. Supports binary, OvR, OvO. Kernel type and component order are preserved in fitted metadata. The OvO oracle carries row IDs through sklearn's numeric validation, then decodes inside the sequence kernel. | C, S |
| `KernelContract`, `KernelEvaluation`, `Kernel.from_custom`, `KernelLike` | Native extension/leaf contracts. Dense custom snapshots accept Float64 input, compose in built-in trees, and require immutable evaluation. Structured batches use the typed estimators. | T, S, V |
| `GaussianProcessRegressorAPI`, `GaussianProcessClassifierAPI`, `GaussianProcessPosterior`, `GaussianUncertainty` | Capability traits with associated input/output types; the plumbing probes validate signatures and negative conformance. | T |
| `GaussianProcessRegressorParams`, `GaussianProcessClassifierParams`, `PredictionResult`, `LikelihoodResult`, `LatentMoments`, `OptimizationResult`, `LogMarginalLikelihood`, `GPROptimizer`, `FminLBFGSB` | Typed configuration, result and optimizer contracts. The shape and mutation behavior is exercised through the estimator and optimizer entry points. | R, C, A, T |
| `Bounds`, `KernelParams`, `ParamValue` | Native raw bound and typed kernel parameter representations, including fixed/anisotropic bounds and ordered nested traversal. | K, F |
| `GaussianProcessSearchAdapter` | Dense GPR adapter for typed Float64 candidates, scalar alpha and nested numeric parameters on an explicit kernel; supplies unshuffled default folds and R². Heterogeneous grids, classifier search adapter, and custom typed kernel search need new adapters/parameter contracts. | G |
| `serialization.KernelSchema`, `serialization.GaussianProcessRegressorSchema` | Experimental, native format. Built-in trees, separate learned/configured state, fitted/unfitted regressors with default optimizer or `None`; schema rejects custom leaves. No GPC schema, typed custom kernel codec, or Python pickle interoperability. Add opt-in schemas once component state and codec validation are specified. | F |

## Tracker #25 disposition

| Part | Disposition on current main |
| --- | --- |
| 1. Classifier | Integrated in `eeeefce9` and `d27295df`. Dense/structured Laplace classifiers, multiclass components and parity are above. XOR and Iris notebooks landed in `ee5b4444`. `plot_gpc.py`, `plot_gpc_isoprobability.py` and the two cross-family classification gallery panels were outside the requested XOR/Iris notebook slice. A follow-up can add these replays with pinned probability-grid and classification checks. |
| 2. User-defined and structured kernels | Integrated through `ad411868`, `231bb70e`, `8a8f5a3c`, `320620e1`, `1dc229a7`. Typed structured GPR/GPC, custom vector leaves and the KernelRidge adapter cover native extension. Python subclassing and the three mixins remain outside the native inheritance model. See [KernelRidge coverage](kernel_ridge.md) for its remaining kernel scope. |
| 3. Nested search and cross-family composition | GP slice integrated in `8252d2b4`: scoped numeric nested search has a public adapter and parity fixture. Shared `BaseEstimator.Params` now requires `Copyable & Deinitable` and GP search carries no redundant conformance restriction. General heterogeneous/shared nested routing follows [model selection coverage](model_selection.md). |
| 4. Ill-posed optimization | Informational. Historical notebook investigation found cancellation with RQ alpha bounds up to `1e15` and poor conditioning for squared DotProduct with tiny diagonal noise. At common theta historical checks compare posterior algebra; optimized endpoints can diverge. Retain the notebook diagnostics; investigate only a reproducible issue on a well-conditioned input. |
| 5. Small API items | Named hyperparameters and integer powers integrated in `676cd93f`; prior multi-target singleton mean shape in `cce43ab4`; built-in kernels/dense GPR persistence in `d67931ad`. Single-target array shape and unsupported schema types are documented above. |
| 6. Mixture sampling | Mixture-owned. `d0fe3668` is already an ancestor of current main. [`src/moxie/mixture/_gaussian_mixture.mojo`](../src/moxie/mixture/_gaussian_mixture.mojo) uses `check_valid="warn"` on the shared sampling path. Mixture was outside the GP rerun. |
| 7. Notebooks | Integrated in `41f13479`, `922aeb10`, `302671b5`. [Periodic GPR/KRR comparison](../notebooks/gaussian_process/plot_compare_gpr_krr.ipynb), [noisy targets](../notebooks/gaussian_process/plot_gpr_noisy_targets.ipynb) with fixed restart seed, and [CO₂ forecasting](../notebooks/gaussian_process/plot_gpr_co2.ipynb). The CO₂ replay uses a seeded synthetic monthly series, fixed RQ alpha and bounded optimization to stay offline and reproducible. Exact gallery replication requires pinning an offline copy of the OpenML data and its settings. |
| 8. Shared adaptations | Recorded above and in [interfaces](../docs/interfaces.md). GPR's warning-and-draw behavior is implemented and has a dedicated regression test. |

The supplied open implementation PR list was empty. There are no implementation
PRs to review, salvage or close. The read-only `moxie-ticket-25` checkout was
clean at `d0fe3668`, already reachable from current main. Its GP diff against
main contains no unique pending work; main adds the `cdadef27` class-accessor
and pipeline integration. The 16 available delivery reports were used to
locate landed work, including mixture. There was no `25-011/result.json` in
the supplied report set.

## Evidence provenance

The October 24 verification (2,460 kernel, 1,262 pairwise, 255 GPR comparisons
and 90 passing notebook checks) predates the November classifier and extension
deliveries. The notebook and isolated-consumer results in those reports are
historical. The November reports located the native and pinned-source
fixtures listed above. Their pass counts do not establish coverage for this
checkout. Current reruns and any deviations from the standard entry points
are recorded below.

### Current baseline rerun

Assembled current sources with `shared/assembly/tools/assemble_family.py` and
the existing `../moxie/.pixi/envs/default` environment (Mojo 1.0.0, installed
Python support scikit-learn 1.9.1, NumPy 2.5.3, SciPy 1.18.1). The parity
scripts load pinned GP source, with installed support modules where documented.
The private manifest only relocated the Snappy asset and its license files
to `builds/final-25/` because the default manifest expects a repository-local
Pixi installation. The compiler used `-O3 --fp-mode=contract=off`.

- Passed native contracts: regression 16, classification 5, kernels 15,
  algebra/optimizer 5, serialization 5, plus structured/custom vector,
  family capabilities, plumbing, and both GP examples.
- Passed pinned comparisons: kernel 2,985 across 45 kernels × 5 datasets,
  pairwise 1,262 across 22 cases, GPR 295 across 17 cases, GPC 572 plus seeded
  restart checks, structured 57, custom dense kernels 37, and nested search
  (30 fold scores, best parameters and 30 refit values).
- Scoped entry points: build the corresponding `tests/gaussian_process/**/*.mojo`
  driver with `-I builds/deps`, put the binary at the matching path under
  `builds/tests/gaussian_process/`, then run the Python scripts listed in the
  source/test key. The regular kernel tolerance is `1e-12` relative and
  `1e-13` absolute for Float64; Float32 and forward differences use wider
  tolerances. GPR and GPC use fixture-specific tolerances for optimization and
  propagated posterior variation. These are fixture results; they do not
  repeat the notebooks, isolated consumers, or all upstream estimator checks.
- GP negative capability probes rejected missing kernel and predictor methods.
  The native nested-pipeline probe passed. Its stock oracle requires an installed
  sklearn build at the pinned revision and rejected the locked environment's
  Pipeline source. Re-running the same fixture with the pinned Pipeline,
  StandardScaler and array API source preloaded over the installed support
  modules passed exact class/prediction checks and agreed to `1.08e-13` on
  probabilities. No environment install was required.
- Compiler output includes the existing recursive subtree-copy warning in
  `kernels.mojo`; kernel tree and serialization fixtures still pass.

### Classifier probability availability

The review added the native availability trait and made multiclass OvO raise
the pinned unsupported-mode error before validating query features. Native
contracts exercise trait dispatch, unfitted and cloned estimators, active
and pending strategies, a failed refit, and an OvO-configured binary refit.
The updated GPC driver checks availability against a real
`predict_proba` call on the pinned classifier for both feature dtypes.
It passed 644 comparisons and restart checks, including explicit binary OvO.

### Boolean and Int32 classifier labels

GPC now accepts the full numeric label set of the shared encoder.
The pinned classifier parity fixtures include a Boolean binary fit and an
Int32 OvR fit with both signed Int32 extremes. The Mojo driver requires
`classes_()` and `predict()` to return the configured label dtype.
Both fixtures check labels, probability columns, score, and fitted quantities
against the pinned source. Maximum absolute differences were `4.55e-13`
for Boolean and `2.89e-13` for Int32.

After both fixes, the classification contracts, structured probe, and custom
vector probe were rebuilt and passed. The assembled family
`python tools/gaussian_process_checks.py parity-only` entry point passed all
seven suites, including 675 dense GPC comparisons and restart checks.
