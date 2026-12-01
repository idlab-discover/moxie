# Semi-supervised API coverage

Source audit at Moxie `38526b58` against local scikit-learn
`4358542a1bd39af2e7e1cbace8b9fed067473c5b` (1.10.dev0), the revision in
[the interface contract](../docs/interfaces.md). The reference exports exactly
`LabelPropagation`, `LabelSpreading` and `SelfTrainingClassifier` in
`sklearn/semi_supervised/__init__.py`. Their primary reference sources and tests
are `sklearn/semi_supervised/_label_propagation.py`,
`sklearn/semi_supervised/_self_training.py`,
`sklearn/semi_supervised/tests/test_label_propagation.py`, and
`sklearn/semi_supervised/tests/test_self_training.py` in the pinned checkout.

## Public API

**Dense** means implemented for the documented native inputs. **Adapted**
means the native contract deliberately differs. **Partial** means a supported
subset has a concrete open case. **Deferred** means the API or branch is absent.
Evidence identifiers refer to the paths below. The graph rows apply separately
to both public graph estimators except where specified.

| API | Status | Current behavior and evidence |
| --- | --- | --- |
| `LabelPropagation` | Dense | Hard clamping, Float32/Float64 features, shared graph implementation G. Tests E, F, P. |
| `LabelSpreading` | Dense | Soft clamping and normalized graph, Float32/Float64 features, G. Tests E, P. |
| Graph `kernel` | Adapted | RBF default. A callable uses `kernel="callable", affinity=provider` with the statically typed `DenseAffinity` contract. The provider returns a training-by-query Float64 matrix. G, A, E, P. |
| Graph `kernel="knn"` | Deferred | Raises on fit. Connectivity/distance graph storage and sparse propagation belong to the separate sparsity backlog. E. |
| Graph `gamma` | Dense | Defaults to 20, finite and nonnegative. P varies it. |
| Graph `n_neighbors` | Partial | Defaults to 7 and validates a positive count. It has no active consumer until KNN graphs are implemented. G. |
| Graph `max_iter` | Dense | Positive, defaults to 1000 for propagation and 30 for spreading. E, P. |
| Graph `tol` | Dense | Defaults to 1e-3, finite and nonnegative. G, P. |
| Graph `n_jobs` | Partial | Optional Int, defaults to None. RBF has the same no-effect behavior as the oracle. Parallel neighbor jobs depend on the deferred graph branch. G. |
| Spreading `alpha` | Dense | Defaults to 0.2 and must lie in (0, 1). G, E, P. |
| Graph `fit` | Adapted | Rank-two finite dense NDArray or typed ColumnTable, integer -1 sentinel or tagged labels, fluent mutable borrow. Tagged Int still reserves -1. G, E, F, P. |
| Graph `predict` | Dense | Class at probability argmax, first class on ties. Owned label list. G, E, P. |
| Graph `predict_proba` | Dense | Float64 matrix in fitted class order. Disconnected rows yield IEEE NaNs at inference. G, A, E, P. |
| Graph `score` | Dense | Accuracy with optional finite weights and nonzero total. Supports negative weights and typed pipeline routing. G, E, P `graph_score_routing_cases`. |
| Graph `get_params`, `set_params` | Adapted | Owned `GraphParams` and fluent named setters. The shared graph specialization exposes unused `alpha` for propagation and a native `affinity` field. G, F. |
| Graph `clone`, fitted-state query | Adapted | `moxie.base.clone` invokes configuration-only cloning. `__sklearn_is_fitted__` and inference guards check native state. G, E, F. |
| Graph `X_` | Adapted | Independently owned feature snapshot, including strided input. G, E. |
| Graph `classes_`, `get_classes` | Adapted | Sorted owned labels, sentinel excluded. Native getter copies fitted class order and raises before fit. G, E, P. |
| Graph `label_distributions_` | Dense | Float64 (samples, classes), separate from the query normalization path. G, E, P. |
| Graph `transduction_` | Adapted | Owned label list in training row order. G, E, P. |
| Graph `n_features_in_`, `n_iter_` | Dense | Feature width and reference iteration accounting. G, E, P. |
| Graph `feature_names_in_` | Adapted | Owned optional names via ColumnTable, ordered schema validation and positional refit reset. Named/positional switching omits Python warnings. G, P `named_graph_cases`. |
| Graph `set_score_request`, `get_metadata_routing` | Adapted | Typed score-weight request or alias, owned snapshot, unset fit request. G, P `graph_score_routing_cases`. |
| Graph `converged_`, `fit_warnings` | Adapted | Native convergence flag and owned warning records in lieu of Python warning emission. G, E `fit_warning_lifecycle`, P. |
| `SelfTrainingClassifier` | Dense | Iterative pseudo-labeling and final supervised fit. S, E, P. |
| Self-training `estimator` | Partial | Explicit typed adapter, default missing estimator raises at fit. Adapters cover many native classifiers, plus custom fitted class/probability readers. The missing native probabilistic SGD base blocks the literal Newsgroups gallery. See below for Boolean composition gap. S, N, P. |
| Self-training `threshold`, `criterion` | Dense | Defaults 0.75 and `"threshold"`; strict comparison, with cutoff cast to the native probability dtype for Float32. Also accepts `"k_best"`. S, P `threshold_precision_cases`. |
| Self-training `k_best` | Adapted | Defaults to 10 and must be positive. Ties across the cutoff select earliest input rows. The oracle's unstable partition can select other rows and change subsequent state. S, P `k_best_boundary_case`. |
| Self-training `max_iter` | Dense | Defaults to 10. Zero still fits the labeled rows, None stops on exhaustion or no change. S, E, P. |
| Self-training `verbose` | Dense | Defaults to false, prints per iteration when samples gain labels. Source inspected. Exact stdout has no dedicated oracle assertion. S. |
| Self-training `fit` | Partial | Fluent fit for dense arrays and ColumnTable. Supports sentinel Int or tagged targets, including real -1 with `integer_sentinel=False`. Feature finiteness is delegated to the adapted child. Arbitrary child fit metadata has no family route. S, E, P. |
| Self-training `predict` | Adapted | Delegated through the fitted adapter. Method and shared trait require a predicting adapter. S, C, P. |
| Self-training `predict_proba`, `has_predict_proba` | Adapted | Fitted adapter availability and shape checked, Float64 result. Direct method works for probability-only bases, shared probability trait requires prediction. S, N, P `unscored_classifier_cases` and `svc_probability_availability_cases`. |
| Self-training `predict_log_proba`, `has_predict_log_proba` | Adapted | Requires a log-probability adapter; fitted availability is independent of ordinary probabilities, including nested wrappers. S, N, C, P. |
| Self-training `decision_function` | Adapted | Requires decision capability and delegates with native Float64 response. S, C, P `logistic_cases` and `direct_svc_cases`. |
| Self-training `score` | Adapted | Delegates to the fitted scoring adapter. Explicit weights and metadata aliases require matching adapter capabilities. Pinned sklearn delegates too and routes extra arguments only when metadata routing is enabled. S, P `self_training_score_routing_cases`. |
| Self-training `get_metadata_routing` | Partial | Returns a typed score request on compatible bases. Reference routes fit and multiple inference methods as well. A request-aware pseudo-label row-slicing contract is needed before adding fit weights. S, P. |
| Self-training `get_params`, `set_params`, `clone`, fitted-state query | Adapted | Owned typed configuration and recursive unfitted clone. Child configuration is represented by the adapter field; Python `estimator__*` paths and heterogeneous dict traversal are outside the native parameter contract. S, F, P. |
| Self-training `estimator_` | Adapted | Optional independently owned fitted adapter. S, E, P. |
| Self-training `classes_`, `get_classes` | Adapted | Owned fitted classes in adapter order. Direct getter works for all adapters and returns the wrapper's target representation. Shared class trait currently requires both prediction and scoring. S, P `nested_unscored_classifier_case`. |
| Self-training `transduction_`, `labeled_iter_` | Adapted | Tagged owned label list and an Int list. None replaces the unlabeled sentinel in transduction. S, E, P. |
| Self-training `n_iter_`, `termination_condition_`, `n_features_in_` | Dense | Reference iteration count and termination precedence, fitted feature width. S, E, P. |
| Self-training `feature_names_in_` | Adapted | Owned optional ColumnTable names checked by the wrapper. The fitted child receives positional arrays. S, P `named_input_cases`. |
| Self-training `fit_warnings` | Adapted | Owned records for fully labeled inputs and oversized k-best. Child warnings remain on the child. Verbose progress is separate. S, E, P. |
| Sparse features/targets and sparse callable affinities | Deferred | Family contracts use dense storage and list targets. Sparse row slicing, graph operations and sparse output need the separate storage/backlog work in parts 3–4. |
| Python estimator reflection, tags, exception classes, and bindings | Deferred | Native traits express capabilities and Mojo errors carry descriptive prefixes. Python-facing equivalents need a bindings and reflection contract in the shared owner. |
| Native model files | Deferred | This family has no schemas or reconstruction tests. Persistence is opt-in and needs family state schemas, including an explicit supported-adapter policy for self-training. |

### Native exports and extension points

| Export | Implementation and evidence |
| --- | --- |
| `SemiSupervisedClassifier` | [`_base.mojo`](../families/semi_supervised/src/moxie/semi_supervised/_base.mojo). Graph estimator composition trait, compiled in F and the family contract suite. |
| `GraphClassifierAdapter` | S. Both graph estimators, including typed callable affinities. P `callable_graph_self_training_cases` and graph pipeline batches. |
| `GaussianNBAdapter` | [`_gaussian_adapter.mojo`](../families/semi_supervised/src/moxie/semi_supervised/_gaussian_adapter.mojo). Base probabilities/log probabilities, prediction and weighted score, E and P. |
| `LogisticRegressionAdapter` | [`_logistic_adapter.mojo`](../families/semi_supervised/src/moxie/semi_supervised/_logistic_adapter.mojo). Dense native logistic regression with Int64 labels and weighted scoring, P `logistic_cases` and `text_self_training_pipeline_case`. |
| `CalibratedClassifierAdapter` | [`_calibrated_adapter.mojo`](../families/semi_supervised/src/moxie/semi_supervised/_calibrated_adapter.mojo). Float64 features and integral labels exactly representable in its documented calibration range, P `calibrated_svc_cases`. Native-label calibration can also use N. |
| `SVCAdapter`, `CallableSVCAdapter`, `adapt_floating_svc` | [`_svc_adapter.mojo`](../families/semi_supervised/src/moxie/semi_supervised/_svc_adapter.mojo). Configured SVC probabilities, typed callable kernels, native floating labels via tagged targets, and delegated scoring. E and P `direct_svc_cases`, `floating_svc_pipeline_cases`. Precomputed pairwise inputs are rejected because self-training does not slice both axes. |
| `ClassifierAdapter`, `NumericClassifierAdapter` | N. Native class getter or typed reader, optional scorer, optional fitted availability hooks, Float32/Float64 matrices and single-output response lists. P covers LDA, GaussianNB, BernoulliNB, logistic, KNN, trees, calibrated bases and nested wrappers. The numeric alias resolves Int explicitly for compiler inference in composition. |
| `adapt_integral_classifier`, `adapt_floating_classifier` | N. Retain the source scalar label type and use tagged targets. P covers explicit readers, signed -1 and adjacent UInt64 labels above Float64's exact integer range. |
| `adapt_boolean_classifier` | Partial at audit baseline. N supports Boolean list classifiers with shared class and probability traits. A predicting but unscored nested wrapper lacks the shared class trait and the helper has neither a nested overload nor an explicit Boolean class-reader overload. P `boolean_classifier_cases` covers GaussianNB and LDA on the established paths. |

Source and test identifiers:

- G [`_label_propagation.mojo`](../families/semi_supervised/src/moxie/semi_supervised/_label_propagation.mojo).
- A [`_affinity.mojo`](../families/semi_supervised/src/moxie/semi_supervised/_affinity.mojo) and [`_probability.mojo`](../families/semi_supervised/src/moxie/semi_supervised/_probability.mojo).
- S [`_self_training.mojo`](../families/semi_supervised/src/moxie/semi_supervised/_self_training.mojo) and [`_contracts.mojo`](../families/semi_supervised/src/moxie/semi_supervised/_contracts.mojo).
- N [`_numeric_adapter.mojo`](../families/semi_supervised/src/moxie/semi_supervised/_numeric_adapter.mojo).
- E [`test_estimators.mojo`](../families/semi_supervised/tests/test_estimators.mojo).
- F [`test_fluent.mojo`](../families/semi_supervised/tests/test_fluent.mojo) and [`test_contracts.mojo`](../families/semi_supervised/tests/test_contracts.mojo).
- C [`test_capabilities.mojo`](../families/semi_supervised/tests/test_capabilities.mojo), [`test_plumbing.mojo`](../families/semi_supervised/tests/test_plumbing.mojo), [compile-fail probes](../families/semi_supervised/tests/compile_fail).
- P [`parity.py`](../families/semi_supervised/tools/parity.py). The runner verifies loaded algorithm sources against the pinned Git object and uses the installed sklearn package for supporting runtime pieces unless the runner explicitly loads or verifies those pieces too.

## Tracker #28 disposition

| Part | Disposition | Remaining work |
| --- | --- | --- |
| 1. Base estimators | Substantially delivered. `b7ab5f5e` logistic, `db099192` calibrated SVC, `e7883e8c` direct SVC. Shared `ClassifierClasses` now exists. N and the dedicated adapters compose with typed capabilities. P has direct SVC, calibrated SVC, logistic and dense document cases. | Literal SGD Newsgroups still needs a native probability-capable `SGDClassifier` from the linear-model owner, plus sparse text composition from the storage backlog. The dense document fixture uses logistic regression. Boolean reader/nesting gap above. |
| 2. Pipeline and model selection | Delivered for compatible dense traits in `95421e2b`. Self-training conforms to `SupervisedEstimator`, and Pipeline requires a predicting adapter. The Iris notebook uses typed `DenseSupervisedAdapter` with integer labels for KFold and threshold search. | Generic CV/search uses typed adapters and callbacks. The current documented bridge assumes `List[Int]` targets and a scorer. Tagged targets need a model-selection adapter with matching slicing/scoring. |
| 3. KNN graph | Deferred by maintainer. | Keep explicit fit rejection until the sparsity backlog supplies the graph/storage contract. The native KNN classifier can already serve as a self-training base via an explicit class reader. |
| 4. Sparse input | Deferred by maintainer. | The checklist lives in the local `../moxie-sparsity/sources/pr-28.md`; resume there once storage and slicing are available. |
| 5. Build and assembly | Historical codec repair `4b4a29a`; family runner now precompiles its assembled package and checks both isolated consumers. | Root-wide acceptance remains #20 part 1. Use the existing locked Mojo 1.0.0 Snappy artifact for this worktree. |
| 6. k-best ties | Deterministic native order retained and explicitly tested by P. | Exact NumPy partition selection would require choosing a NumPy version/implementation and adding cross-cutoff fixtures; the current contract uses input order. |
| 7. GaussianNB rounding | Informational, naive_bayes owner #7. Historical GaussianNB threshold replay observed boundary flips within the underlying probability tolerance. | If owner changes the log-sum-exp operation order, rerun the saturated-probability notebook and threshold fixtures. |
| 8. Ergonomics | Warning delivery now uses `FitWarning` records. Propagation's unused alpha, typed callable affinities, tagged labels/transduction, and typed parameter updates remain documented adaptations. | A separate graph parameter type would change callers of the shared `GraphParams` API. Python-style string routing depends on a shared parameter design. |

Open implementation PRs supplied for disposition: none. Tracker #28 is the
administrative tracking PR. No implementation PR is pending diff review or
salvage from that list. The interrupted local checkout at
`../moxie-ticket-28` has uncommitted changes to N, P and the family API guide.
These propose Boolean reader and nested overloads with corresponding parity.
They apply at the current baseline and are pending integration and validation
at the time of this map's initial commit.

## Verification record

- Historical evidence includes the October 24 verification (106 oracle cases
  at that revision), the November delivery reports `28-001` through
  `28-057`, and the saved outputs of the [digits notebook](../notebooks/semi_supervised/plot_label_propagation_digits.ipynb),
  [threshold notebook](../notebooks/semi_supervised/plot_self_training_varying_threshold.ipynb)
  and [Iris notebook](../notebooks/semi_supervised/plot_semi_supervised_versus_svm_iris.ipynb).
  The earlier notebook GAP totals predate adapter and composition deliveries.
  The historical reports are navigation aids, and two result files are empty
  or unreadable as JSON (`28-016`, `28-057`).
- At the initial map commit, the local pinned source revision and current
  implementation were inspected. The family contract runner had started.
  Earlier recorded numerical results and notebook outputs are historical.
  Notebook replay, root acceptance, and the literal Newsgroups gallery have
  no fresh evidence here. The first requires the notebook environment and
  pinned wheel, the second is an owner-wide gate, and the third requires
  sparse text support and native probabilistic SGD.
