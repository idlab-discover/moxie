# Neural-network API coverage

Tracker [#29](https://github.com/idlab-discover/moxie/pull/29) compared with
local scikit-learn 1.10.dev0 at `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
The table follows the pinned public exports and inherited estimator methods.
Source inspection is against Moxie `38526b58`. The current root
[manifest](../DEPENDENCIES.json) assembles the three native estimators in
`moxie.neural_network`. Dense training and inference are pure Mojo.

## Source and test key

| Key | Implementation and evidence |
| --- | --- |
| R | [RBM](../families/neural_network/algorithms/rbm/src/moxie/neural_network/_rbm.mojo) and [sampling contract](../families/neural_network/src/moxie/neural_network/_contracts.mojo). Oracle `sklearn/neural_network/_rbm.py` and `sklearn/neural_network/tests/test_rbm.py`. |
| RC | [RBM native estimator contracts](../families/neural_network/algorithms/rbm/tests/test_estimator.mojo) and [composition](../families/neural_network/algorithms/rbm/tests/test_composition.mojo). |
| RP | RBM pinned [kernel](../families/neural_network/algorithms/rbm/tests/kernel_parity.py), [estimator](../families/neural_network/algorithms/rbm/tests/estimator_parity.py) and [lifecycle](../families/neural_network/algorithms/rbm/tests/lifecycle_parity.py) comparisons, each with a matching `*_dump.mojo` in the same directory. |
| M | [MLP wrappers](../families/neural_network/src/moxie/neural_network/_api.mojo) and [model/params](../families/neural_network/src/moxie/neural_network/_mlp_model.mojo). Oracle `sklearn/neural_network/_multilayer_perceptron.py`, `_base.py`, `_stochastic_optimizers.py` and `tests/test_mlp.py` in that module. |
| E | MLP [objective](../families/neural_network/shared/mlp_engine/src/moxie/neural_network/_mlp_engine.mojo), [L-BFGS](../families/neural_network/shared/mlp_engine/src/moxie/neural_network/_mlp_lbfgs.mojo) and [stochastic engine](../families/neural_network/shared/mlp_engine/src/moxie/neural_network/_mlp_stochastic.mojo). Engine [tests](../families/neural_network/shared/mlp_engine/tests) include `parameter_parity.py`, `objective_parity.py`, `lbfgs_parity.py` and `stochastic_parity.py`, each with a matching dump. |
| MC | [MLP native fit contracts](../families/neural_network/tests/test_mlp.mojo), [incremental contracts](../families/neural_network/tests/test_mlp_incremental.mojo) and [composition](../families/neural_network/tests/test_mlp_composition.mojo). |
| MP | MLP pinned [fit, warm start, validation stopping and routed ordinary fit](../families/neural_network/tests/mlp_parity.py) and [incremental/routed/label-domain comparisons](../families/neural_network/tests/mlp_incremental_parity.py), each with a matching dump. |

## BernoulliRBM

| Public API | Coverage and difference | Source and checks |
| --- | --- | --- |
| `n_components=256` | Dense implementation. | R, RC, RP |
| `learning_rate=0.1` | Positive finite value, matching the pinned open interval. | R, RC, RP |
| `batch_size=10` | Dense minibatches and persistent particles. | R, RC, RP |
| `n_iter=10` | Zero iterations initializes fitted arrays. | R, RC, RP |
| `verbose=0` | Reference text format, with native wall-clock value. | R, RP |
| `random_state=None` | Integer seed or explicit mutable `RandomState` per call. None without a context raises. | R, RC, RP |
| `fit(X, y=None)` | Dense Float32/64 NuMojo matrices, optional ignored target or explicit RNG overload. | R, RC, RP |
| `partial_fit(X, y=None)` | Float64 model accepts both batch dtypes. Float32 model accepts Float32 after ordinary fit. A fresh Float32 model cannot represent the pinned first call's Float64 state. Use the Float64 model to start incrementally. All overloads return a mutable borrow of the same model, including calls with a mutable RNG or promoted batches. | R, RC, RP |
| `transform(X)` | Dense hidden probabilities in model dtype. | R, RC, RP |
| `fit_transform(X, y=None)` | Dense results, explicit RNG overload. Works in Pipeline and FeatureUnion. | R, RC, RP |
| `gibbs(v)` | Dense Boolean samples via owned advancing stream or mutable RNG argument. | R, RC, RP |
| `score_samples(X)` | Pseudo-likelihood vector, seeded calls deterministic, explicit context advances. No public aggregate `score` in either implementation. | R, RC, RP |
| `get_feature_names_out(input_features=None)` | Native `List[String]`, generated names based on fitted width, supplied names checked for length. | R, RC |
| `set_output(transform=...)` | Missing even for native selected containers. Adopt shared `ConfigurableTransformOutput` and test output state across clone and composition. Pandas/Polars require bindings. | R, [output traits](../src/moxie/base.mojo) |
| `get_metadata_routing()` | Missing; pinned estimator has an empty request set. No metadata consumed by the native RBM. Add a typed empty snapshot if an RBM consumer needs to introspect it. | R |
| `get_params(deep=True)` | Typed `RBMParams` snapshot. | R, RC |
| `set_params(**params)` | Typed record and named fluent updates. Nested optional distinguishes keeping and clearing the seed. | R, RC, RP |
| `components_` | Public fitted matrix, physical C layout versus pinned F layout. | R, RC, RP |
| `intercept_hidden_` | Public fitted vector in model dtype. | R, RC, RP |
| `intercept_visible_` | Public fitted vector in model dtype. | R, RC, RP |
| `h_samples_` | Public fitted particles in model dtype. | R, RC, RP |
| `n_features_in_` | Public field with an unfitted sentinel; `get_n_features_in()` guards fitted access. | R, RC |
| `feature_names_in_` | Missing because dense arrays carry no column labels. Add named-input handling before exposing it. | R |
| `random_state_` | Lazy advancing state is private or caller-owned. Test stream behavior through calls and restore, without exposing a mutable Python RNG attribute. | R, RP |

All ordinary RBM array methods take their compile-time feature dtype. Integer
or mixed-dtype inputs outside the incremental overload need caller conversion.
The public learned arrays start empty. The pinned sample method keyword is
`v`, while the native method uses `X`.

## MLPClassifier and MLPRegressor

Each row applies to both estimators unless marked classifier or regressor.

| Public API | Coverage and difference | Source and checks |
| --- | --- | --- |
| `hidden_layer_sizes=(100,)` | `List[Int]` default `[100]`, empty list supports no hidden layers. Python's scalar width needs a one-element list. | M, E, MC, MP |
| `activation="relu"` | Identity, logistic, tanh, relu. | M, E, MP |
| `solver="adam"` | L-BFGS, SGD, Adam. Bounded parity. See part 1 for full-budget differences. | M, E, MP |
| `alpha=0.0001` | Coefficient L2, with weight-sum scaling. Only finite values accepted. | M, E, MP |
| `batch_size="auto"` | `Optional[Int]`, None selects auto. Stochastic clipping emits a native warning. | M, E, MC, MP |
| `learning_rate="constant"` | SGD constant, invscaling and adaptive. | M, E, MP |
| `learning_rate_init=0.001` | SGD and Adam; finite positive values. | M, E, MP |
| `power_t=0.5` | SGD inverse scaling; finite nonnegative values. | M, E, MP |
| `max_iter=200` | Solver budget; stochastic incremental calls take one epoch. | M, E, MP |
| `shuffle=True` | Stochastic minibatch shuffle. | M, E, MP |
| `random_state=None` | Integer seed or explicit mutable `RandomState`; None without context raises. | M, MC, MP |
| `tol=0.0001` | Finite nonnegative tolerance. | M, E, MP |
| `verbose=False` | Boolean flag; stochastic trace uses Mojo formatting and native warning records. SciPy's L-BFGS display is not reproduced by the native optimizer. Exact trace parity is unverified. | M, E, MC |
| `warm_start=False` | Reuse compatible fitted topology, activation of the output and target domain. Native state independently owns early-stopping checkpoints and can initialize history across solver/mode switches where Python may raise. | M, E, MC, MP |
| `momentum=0.9` | SGD momentum. | M, E, MP |
| `nesterovs_momentum=True` | SGD Nesterov. | M, E, MP |
| `early_stopping=False` | Stochastic held-out scoring and best-parameter restoration. At least two validation rows required in both implementations. Incremental use raises and L-BFGS ignores the flag. See the warm-start row for native behavior when switching stopping modes. | M, E, MC, MP |
| `validation_fraction=0.1` | Pinned splitter semantics in bounded stratified/unstratified fixtures. | M, E, MC, MP |
| `beta_1=0.9` | Adam decay. | M, E, MP |
| `beta_2=0.999` | Adam decay. | M, E, MP |
| `epsilon=1e-8` | Adam stabilizer, finite positive values. | M, E, MP |
| `n_iter_no_change=10` | `Optional[Int]`, None represents infinite patience. | M, E, MC, MP |
| `max_fun=15000` | Native L-BFGS objective-evaluation budget. | M, E, MP |
| `loss="squared_error"` (regressor) | Squared error and Poisson. Poisson requires finite nonnegative targets. | M, E, MC, MP |
| `fit(X, y, sample_weight=None)` | Fluent dense Float32/64, explicit RNG and keyword weights in feature dtype. Weight sum must be finite and nonzero. Classifier accepts integer, Boolean and integral floating labels representable by its Int64 encoder, or dense zero-one indicators. String labels need an encoder/typed storage adapter and are unsupported. Regressor accepts single and multiple outputs. | M, MC, MP |
| `partial_fit` | Fluent SGD/Adam, one epoch, optional weights and RNG; classifier requires full `classes` on first call and validates indicator column domains. L-BFGS raises under the native stochastic contract. Pinned classifier hides the method for L-BFGS and pinned regressor can run a full solve through it. | M, MC, MP |
| `predict(X)` | Classifier preserves label dtype, including multilabel indicator dtype (pinned Boolean/float indicator predictions are integer). Regression flattens one output. Default dtype is the feature dtype; request Float64 for unrounded Float32-input L-BFGS predictions. | M, MC, MP |
| `predict_proba(X)` (classifier) | Two columns for binary and one-class models, ordered columns for multiclass, independent columns for multilabel. Default feature dtype or explicit Float64. | M, MC, MP |
| `predict_log_proba(X)` (classifier) | Log in fitted precision before casting, including saturation. Default feature dtype or explicit Float64. | M, MC, MP |
| `score(X, y, sample_weight=None)` | Accuracy/subset accuracy or uniform-average R². Native errors on nonfinite public regression predictions. | M, MC, MP |
| `get_params(deep=True)` | Owned typed `MLPParams`. | M, MC |
| `set_params(**params)` | Typed record or named fluent updates. Nested optionals distinguish keep and clear. | M, MC |
| `set_fit_request` | Native typed sample-weight request, including alias and decline. | M, MC, MP |
| `set_score_request` | Native typed sample-weight request, including alias and decline. | M, MC, MP |
| `set_partial_fit_request` | Sample weights for both, plus classes for classifier. Requests consumed through typed parent metadata. | M, MC, MP |
| `get_metadata_routing` | Fit and score in an owned `FitScoreMetadataRequest`. Read incremental sample weights and classes through separate getters. Dynamic Python routing/config context is unavailable. | M, MC, MP |
| `classes_` (classifier) | Owned snapshot with sorted classes. Multilabel returns indices in declared label dtype, limiting Boolean models to two columns. | M, MC, MP |
| `coefs_` | Owned layer matrices; feature dtype by default. Explicit Float64 getter retains L-BFGS precision. | M, MC, MP |
| `intercepts_` | Owned layer vectors with same dtype convention as coefficients. | M, MC, MP |
| `loss_` | Float64 getter. | M, MC, MP |
| `best_loss_` | Optional stochastic history; absent for L-BFGS or validation stopping. | M, MC, MP |
| `loss_curve_` | Optional owned stochastic history. | M, MC, MP |
| `validation_scores_` | Optional owned validation history. | M, MC, MP |
| `best_validation_score_` | Optional highest held-out score. | M, MC, MP |
| `t_` | Sample counter. | M, MC, MP |
| `n_features_in_` | Guarded getter and native `get_n_features_in()`. | M, MC, MP |
| `feature_names_in_` | Missing because features enter as an unlabeled matrix. Add named-input handling and name checks on refit/inference before exposing it. | M |
| `n_iter_` | Iterations of current fit call. | M, MC, MP |
| `n_layers_` | Includes input and output layers. | M, MC, MP |
| `n_outputs_` | Number of output units. | M, MC, MP |
| `out_activation_` | Fitted activation name. | M, MC, MP |

## Native conventions and remaining follow-ups

- All three estimators support configuration-only `moxie.base.clone` and
  independent fitted copies. The MLP getters raise before fit and use optionals
  for unavailable histories. Mojo errors carry descriptive prefixes. Native
  `fit_warnings` replace Python warning delivery for MLP. Shared tags, Python
  reflection, repr, heterogeneous parameter dictionaries, and pandas/Polars
  containers would require public contract or binding work.
- Moxie-only exports are `RBMTransformer`, `MLPClassifierAPI`,
  `MLPRegressorAPI`, `MLPParams` and the separate RBM archive schema.
  Their [public traits](../families/neural_network/src/moxie/neural_network/_base.mojo)
  and [capability probes](../families/neural_network/tests/test_capabilities.mojo)
  cover typed integration. MLP persistence needs solver/optimizer state schemas
  and fitted/unfitted, malformed-state and RNG continuation tests.
- Sparse input to all three estimators is deferred. Public signatures accept
  dense NDArray and contain no sparse dispatch. Retain the maintainer's
  sparsity backlog and add sparse lifecycle comparisons when the sparse
  storage and numerical path are available.
- Bounded comparisons use the [family validation tolerances](../families/neural_network/docs/validation.md).
  Large or ill-conditioned problems and arbitrary solver-switching histories
  remain unverified. Extend the pinned fixture matrix before making broader
  parity claims.

## Tracker disposition

| Part | Disposition and next action |
| --- | --- |
| 1. Dense MLP | Implemented by M and E, including all three solvers, multilabel, warm start, validation stopping and stochastic increments. MC/MP cover public methods and composition. The [training-curves gallery](../notebooks/neural_network/plot_mlp_training_curves.ipynb) has historical pinned evidence for 28 stochastic fits. The [alpha gallery](../notebooks/neural_network/plot_mlp_alpha.ipynb) has five independent full-budget endpoint checks out of 15, with checkpoint and fixed-parameter comparisons on all 15. The current numerical rerun reproduces the ten remaining full-budget endpoint differences recorded by delivery 29-056. Circles at alpha 0.1 differs by one test label, with maximum absolute gaps of 0.243 on test probabilities and 0.460 on the mesh. Replay the first diverging line search at fixed parameters against the pinned objective/gradient before tightening endpoint claims. The other gallery examples in #29 are unverified here. Rerun the classifier comparison with MLP enabled, provide local MNIST for the filter example, and validate the inspection, cyclical-feature and release-highlight examples when their additional dependencies are available. |
| 2. Float32 RBM incremental | Delivered in `0df3ea5a`. Fresh Float32 batches use Float64 model storage; post-Float32-fit updates use Float64 positive-phase/update arithmetic and preserve Float32 state. RP exercises both paths. Fixed dtype is the reason a fresh Float32 model rejects incremental fit. |
| 3. Sparse RBM | Maintainer-deferred. Follow the local sparsity backlog `../moxie-sparsity/sources/pr-29.md`. [Negative compile probe](../families/neural_network/algorithms/rbm/tests/compile_no_sparse.mojo) records the exclusion. |
| 4. Literal RBM gallery | Delivered in `66cc8dfb`; the [digits notebook](../notebooks/neural_network/plot_rbm_logistic_classification.ipynb) uses the linear-model owner's Newton-CG LogisticRegression with original settings. Delivery 29-014 records 27 checks. The loose tolerance stops both classifiers at initialization; the notebook also checks learned RBM features separately. |
| 5. Named RBM updates | Delivered in `0d095d2b`, including omitted values and seed clearing in RC. |
| 6. RBM persistence | Delivered in `476a7a00`. [Schema](../families/neural_network/algorithms/rbm/src/moxie/neural_network/rbm_serialization.mojo), [archive contracts](../families/neural_network/algorithms/rbm/tests/test_serialization.mojo), and RP test fitted/unfitted state, invalid archives and continuation of owned RNG. External contexts remain application-owned. |
| 7. RBM performance | Historical implementation `32f62c94` is present. Measurement and optimization are outside this assignment; any current performance claim needs a separate measured run. |
| 8. Build and ownership | Historical family build repair `5261d22` is present. Current [scoped build driver](../families/neural_network/tools/integration.py) assembles live sources in private family builds. Root-wide acceptance remains with #20 part 1. |

## Review and validation provenance

The original tracker and October verification report predate dense MLP training, mixed
RBM increments, RBM named settings and persistence. November delivery JSONs were
used to locate the changes and distinguish bounded oracle checks from gallery
diagnostics. The interrupted `moxie-ticket-29` checkout was clean at
`49c850e3`; its tracked family subtree matched the starting checkout byte for
byte by Git diff, including the stochastic epoch-loss precision fix. There was
no unique family patch to recover. The assigned open implementation PR list was
empty. No administrative or remote operations were made.

## Current scoped validation

The audit used the existing locked Mojo 1.0.0 environment. The comparison
scripts executed pinned method bodies with wheel infrastructure from
scikit-learn 1.9.1, NumPy 2.5.3 and SciPy 1.18.1. OpenMP and OpenBLAS each
used one thread. In this checkout the root manifest's codec path pointed to
a local environment that had not been created. A private copy of the manifest
resolved current sources from their original owners and substituted the
existing locked environment's `mojo_snappy.mojoc` with its current license
assets. The checks used the scoped build and parity functions in
[the family driver](../families/neural_network/tools/integration.py).

- The RBM scoped build ran the kernel, estimator, Pipeline/FeatureUnion and
  archive contracts. Native tests verify chaining through both promoted
  overloads and through `RBMSampling`, and confirm mutation through the
  returned borrow reaches the original model. Against the pinned reference,
  all six kernel cases, six public fit/refit cases, three Float64 incremental
  cases and both-dtype lifecycle sequences passed. The lifecycle comparison
  includes mixed-dtype batches, strided inputs, exact Bernoulli samples and
  continuation after restore. Its maximum absolute errors were
  `1.87e-14` for Float64 and `9.06e-6` for Float32. The plumbing contract
  compiled and ran, and a fresh isolated consumer produced byte-identical
  lifecycle output.
- The public MLP build and native fit and composition contracts passed.
  Pinned comparisons passed for 84 ordinary fits, 252 warm-start snapshots
  and 56 validation-stopping fits, plus weighted routing, mixed-precision
  warm start, Poisson overflow and Float32 probability and log-probability
  cases. Incremental contracts and pinned comparisons passed for 200
  sequence snapshots, 16 routed component snapshots, 26 Boolean-target snapshots and
  26 integral floating-label snapshots. The engine comparisons passed 32
  initialization/packing cases, 40 forward/gradient fixtures, 76 L-BFGS
  fixtures and 206 stochastic snapshots, plus the objective edge cases.
- The alpha gallery's numerical cells reran using that assembly with rendering
  omitted. They passed 102 checks with one tracked gap and zero failures.
  The five asserted full-budget endpoints and the fixed-parameter comparisons
  passed. Iteration counts matched at every checkpoint through 96 iterations.
  All-panel test probabilities differed by at most `1.96e-10` at 48 iterations
  and `6.94e-5` at 96, where the notebook reports probabilities without
  asserting agreement. The ten other full-budget panels remain open as
  described in part 1.
- The RBM digits and MLP training-curves gallery results above are historical.
  Root-wide acceptance remains unverified here.
