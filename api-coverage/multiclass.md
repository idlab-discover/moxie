# Multiclass API coverage

Reviewed Moxie main at `19b19e5c` against the pinned local scikit-learn
`4358542a1bd39af2e7e1cbace8b9fed067473c5b` (1.10.dev0).
The oracle is `../scikit-learn/sklearn/multiclass.py` and
`sklearn/tests/test_multiclass.py` in that checkout. Inherited methods and
request setters also come from `sklearn/base.py` and
`sklearn/utils/_metadata_requests.py`.

[Public exports](../src/moxie/multiclass.mojo) are backed by
[OvR](../src/moxie/_multiclass_ovr.mojo),
[OvO](../src/moxie/_multiclass_ovo.mojo), and
[OutputCode](../src/moxie/_multiclass_output_code.mojo).
Implementation status includes the scoped finalization changes. The test
paths identify coverage in the tree. See the run record for fresh evidence.

## Public API

**OvR** = `OneVsRestClassifier`, **OvO** = `OneVsOneClassifier`,
**OC** = `OutputCodeClassifier`. Test filenames below are under
[`tests/multiclass/`](../tests/multiclass/).

| Public API | Wrappers | Status and behavior | Test evidence |
| --- | --- | --- | --- |
| Constructor and `estimator` | All | Native. Component type and feature dtype are static. Dense Float32/64 features, and outer Int64, integral Float32/64 or `StringTarget` labels. Explicit component adapters are required where native types differ. | `test_public.mojo`, `test_binary_adapter.mojo`, `production_parity.py`, `string_labels_parity.py` |
| `n_jobs=None` | All | Adapted. Job counts use shared-memory threads over independent components. CPU detection uses logical cores, so affinity/cgroup limits and joblib contexts can yield different worker counts. | `test_parallel.mojo`, `test_output_code.mojo` |
| `verbose=0` | OvR | Adapted. Native batch progress is emitted for nonzero verbosity. Text, cadence and worker backend differ from joblib's per-task logging. | `test_discrete_nb_component.mojo`, `ovr_metadata_parity.py` |
| `code_size=1.5` | OC | Native finite positive width multiplier. Zero-width and overflowing codebooks raise `ValueError` before allocation, including tiny positive sizes where the oracle reaches an indexing error. | `test_output_code.mojo`, `output_code_parity.py` |
| `random_state=None` | OC | Adapted. Integer seeds reproduce legacy NumPy draws and `None` uses Moxie's shared stream. Borrow a caller-owned mutable native stream via `fit(..., random_state=...)`; configuration stores a seed, so cloning and persistence never capture stream identity. | `test_output_code.mojo`, `output_code_parity.py`, `production_parity.py --group logistic` |
| `fit(X,y)` | All | Native dense batch fits with fluent mutable borrow and transactional learned state. OvR also fits dense 0/1 multilabel indicators. OvO fits on pair rows and slices dense precomputed kernels by both axes. OvR/OC pass the complete matrix to each nonconstant child. | `test_ovr.mojo`, `test_ovo.mojo`, `test_output_code.mojo`, `test_pairwise.mojo`, corresponding parity runners |
| `fit(X,y,**fit_params)`, `get_metadata_routing()` | All | Partial. Typed weight dictionaries and router traits cover alias, unset, nested and parent routing for eligible components. All three route batch groups to eligible children, and OvO subsets row-aligned metadata per pair. OvR/OC forward the full groups and weights to each nonconstant child. The shared typed contract exposes method-specific requests, with no arbitrary Python metadata values or equivalent `MetadataRouter` introspection tree. | `test_family.mojo`, `test_ovo_metadata.mojo`, `test_output_code_metadata.mojo`, `test_ovr_grouped_fit.mojo`, `test_ovo_grouped_fit.mojo`, `test_output_code_grouped_fit.mojo` and their parity runners |
| `partial_fit(X,y,classes=None,**partial_fit_params)` | OvR, OvO | Adapted for incremental classifier components. An unfitted wrapper requires full classes on its first call. OvR can update dense indicator targets after an ordinary multilabel fit with nonconstant components. OvO may leave untouched pairs unfitted. Its pairwise updates slice rows only and clear stored batch-fit indices. String OvO sends integer bits where the oracle sends empty strings and `"1"` with integer classes, which components such as GaussianNB reject. Routed weights need a child request. Arbitrary metadata and the wrapper's `set_partial_fit_request(classes=...)` remain unsupported. | `test_ovr_partial_fit.mojo`, `test_ovo_partial_fit.mojo`, `{ovr,ovo}_partial_fit_parity.py`, weighted NB groups in `production_parity.py` |
| `predict` | All | Native. Preserves outer label domain, and OvR returns dense indicators for multilabel. OC has a documented exact-distance tie boundary. | `{ovr,ovo,output_code,string_labels,production}_parity.py` |
| `decision_function` | OvR, OvO | Adapted Float64 values. OvR exposes it for decision-capable components and uses a vector for one component. OvO returns a vector for two classes, a vote/confidence matrix otherwise. A constant first child cannot dynamically install a method on a static type as it can in Python. | `test_capabilities.mojo`, `test_ovr.mojo`, `test_ovo.mojo`, `{ovr,ovo}_parity.py` |
| `predict_proba` | OvR | Adapted Float64. Binary uses two columns, multiclass nonzero rows normalize, multilabel returns marginals. `has_predict_proba()` tracks runtime availability for components such as SVC. A constant child is usable through the probability trait but cannot dynamically add it. | `test_capabilities.mojo`, `test_ovr.mojo`, `ovr_parity.py`, `production_parity.py --group svc` |
| `score(X,y,sample_weight=None)`, `set_score_request` | All | Accuracy or OvR subset accuracy with optional Float64 array weights. The inherited Python score-request setter is missing because the wrappers do not expose the shared score request provider. Pass weights directly until score requests are exposed. | `test_ovr.mojo`, `test_ovo.mojo`, `test_output_code.mojo`, `ovr_parity.py` |
| `get_params(deep=True)`, `set_params`, clone | All | Adapted. Owned typed records and keyword overloads preserve component configuration. Nested parameters are typed fields instead of heterogeneous `estimator__param` strings. Clone discards learned state. | `test_composition.mojo`, `test_concrete_adapters.mojo`, `test_tree_component.mojo`, `test_knn_component.mojo` |
| `classes_` | All | Native sorted class arrays or `List[String]`; OvR indicator columns use ordered indices. `get_classes()` returns an owned snapshot via `ClassifierClasses` and uses `StringTarget` for strings. Numeric domains also expose `NumericClassifierClasses`. | `test_public.mojo`, `string_labels_parity.py`, `test_ovr.mojo`, `production_parity.py` |
| `estimators_` | All | Native fitted lists. OvO stores `List[E]`; OvR/OC use `BinaryComponent[E]` for fitted estimators and constant bits or labels. | `test_ovr.mojo`, `test_ovo.mojo`, `test_output_code.mojo` |
| `n_classes_` | OvR, OvO | Adapted fitted query method. | `test_ovr.mojo`, `test_ovo.mojo`, `test_string_labels.mojo` |
| `multilabel_`, `label_binarizer_` | OvR | Adapted fitted query methods. Binarizer is an independent native snapshot with dense output and native string collections. Its return type is defined for the built-in label domains. | `test_discrete_nb_component.mojo` (numeric, string, incremental and serialized modes) |
| `n_features_in_`, `feature_names_in_` | All | Adapted optional fields. Names are ordered strings from a numeric `ColumnTable`. Named inference rejects a changed schema. Raw arrays remain valid positional inputs. Mixing named and unnamed inputs does not reproduce Python feature-name warnings. No pandas column types or dataframe interchange layer. | `test_discrete_nb_component.mojo`, `test_ovo_metadata.mojo`, `test_output_code_metadata.mojo` |
| `pairwise_indices_` | OvO | Native optional list of fitted training indices for each pair. Absent for feature matrices and updates. | `test_pairwise.mojo`, `pairwise_parity.py`, `test_knn_component.mojo` |
| `code_book_` | OC | Native Float64 `(K, int(K * code_size))` codebook. Decision components use −1/+1; others use 0/1. | `test_output_code.mojo`, `output_code_parity.py`, `production_parity.py` |
| sklearn tags, missing values and sparse inputs | All | Partial. Typed `PairwiseInput` preserves the pairwise distinction (OvR/OvO propagate it; OC does not). Missing-feature acceptance depends on the component; no general cross-component NaN conformance gate was rerun. Sparse X, sparse indicator storage and Python tag reflection remain outside the dense contract. | `test_pairwise.mojo`, `pairwise_parity.py`, `production_parity.py --group svc` |

OC has no incremental, probability or decision API. OvO has no probability API.
Transform, fit-predict, feature-name output, log-probabilities and sample
scores are absent from all three pinned estimators.

## Native extensions

| Export or extension | Contract and evidence |
| --- | --- |
| `OneVsRestParams`, `OneVsOneParams`, `OutputCodeParams` | Constructor records with owned child configuration. See the three implementation modules and `test_composition.mojo`. |
| `PairwiseInput`, `pairwise_input`, `MulticlassClassifier`, `MulticlassDecision`, `MulticlassProbability` | Typed capabilities in [`_multiclass_contracts.mojo`](../src/moxie/_multiclass_contracts.mojo). See `test_contracts.mojo`, `test_capabilities.mojo` and `test_pairwise.mojo`. |
| `BinaryAdapter`, `BinaryComponent`, `StringLabels`, `StringTarget` | Shared [binary adapter](../src/moxie/_classifier_binary_adapter.mojo), OvR/OC fitted-child variant, string domain marker and shared target container. See `test_binary_adapter.mojo`, `test_string_labels.mojo` and `production_parity.py`. |
| `fit_warnings` | Per-estimator snapshots replace Python warning emission. Successful calls replace them, failed calls preserve them, and clones and loaded models start empty. See `test_ovr_target_warnings.mojo`, `test_ovo_target_warnings.mojo` and `test_output_code_metadata.mojo --target-warnings`. |
| Native model files | [`multiclass_serialization.mojo`](../src/moxie/multiclass_serialization.mojo) exports opt-in OvR, OvO, OC and binary-adapter schemas. Child schema required. No pickle interoperability or automatic schema registry. Round trips and invalid archives in `test_ovo_serialization.mojo`, `test_output_code_serialization.mojo` and `test_discrete_nb_component.mojo serialized`. |

## Tracker #12 disposition

| Part | Disposition on main and in this finalization | Remaining work |
| --- | --- | --- |
| 1. Production components | Addressed for the requested dense examples. The shared `BinaryAdapter` bridges supported native scalar/string domains for SVC, NuSVC, LinearSVC, LDA/QDA, GaussianNB and Dummy. RidgeClassifier, LogisticRegression, the Float32 tree and Int64-target KNN compose directly. Discrete NB uses its native Int64 array domain. OvR/OvO accept KernelRidge's floating targets and prediction variant. See [component contracts](../docs/multiclass/family.md) and `production_parity.py`. The [overview](../notebooks/multiclass/plot_multiclass_overview.ipynb) uses the direct tree, `precision_recall_parity.py` exercises the LinearSVC gallery composition, the [multilabel notebook](../notebooks/cross_decomposition/plot_multilabel.ipynb) uses an SVC adapter, and the [chain notebook](../notebooks/multioutput/plot_classifier_chain_yeast.ipynb) uses direct logistic OvR. | Arbitrary classifier compatibility still requires a typed feature/target/response contract and copyable fitted child. Plain KernelRidge is ineligible for OC because the pinned wrapper also requires a decision or probability method. Extend production fixtures alongside new component domains. Gallery ports use local data or seeded synthetic data and exercise supported dense paths. |
| 2. Search as component | Addressed for typed refitting GridSearchCV. The [overview notebook](../notebooks/multiclass/plot_multiclass_overview.ipynb) compares all three wrappers around a depth search, including outer fold scores. `test_composition.mojo` covers the refit and nested grid configuration. `test_nested_randomized_search.mojo` and `nested_randomized_search_parity.py` also cover randomized search inside OvR. | Supported adapters must expose matching dense types, per-fit folds and a refitted response. Generic Python parameter dictionaries and arbitrary custom refit forms remain model-selection extensions. |
| 3. Concrete adapter compiler crash | Resolved in the current API. `BaseEstimator.Params` is copyable and deinitializable, and the three wrappers omit the old struct-level constraints on it. `test_concrete_adapters.mojo` names concrete types for CV/search. | Retain concrete and generic composition contracts with compiler upgrades. |
| 4. LogisticRegression | Resolved for dense OvR. Current [linear-model owner](../families/linear_model/) ships native LogisticRegression. `production_parity.py --group logistic` covers all three wrappers plus native caller RNG; the chain notebook checks dense multilabel logistic OvR. | The original sparse text gallery still depends on the deferred sparse stack. |
| 5. OutputCode ties | Documented numerical boundary. `a28e9891` uses the oracle's expanded distance formula. Production parity only permits divergent predictions at exact rational ties, since BLAS accumulation can round an exact tie differently. | Retain the tie allowance and fixtures. A bitwise BLAS guarantee would need a separate reproducibility contract. |
| 6. Deferrals | Sparse remains an explicit maintainer deferral. Named columns, OvR binarizer, caller RNG via fit, native persistence and OvR verbose reporting landed. Typed weight and group routing is available for all three. See the API rows and family guides for differences. | Remaining dense and platform gaps are listed below. |

## Remaining differences and follow-ups

- **Metadata scope.** Route wrapper-owned score weights and incremental class
  declarations through the existing `ScoreMetadataRequestProvider` and
  `PartialFitClassesRequestProvider` contracts. Add Pipeline and incremental
  consumer tests for unset, aliased and explicit requests, and preserve the
  request configuration across clone and native archives. Support for other
  fit parameters needs a shared typed request contract for each value type.
  Combining a caller-owned mutable RNG with OutputCode group routing needs
  additional borrowed-stream overloads and stream-advancement tests. The
  grouped route already supports integer seeds and the default stream.
- **Targets and responses.** Outer labels are limited to the built-in
  Int64/Float32/Float64 and string domains. The binary adapter's wider set of
  component domains applies to children. Any wider outer dtype needs
  fitted-label, binarizer and serialization coverage. Fresh OvR indicator
  updates require a new lifecycle contract because the pinned first call
  establishes a single-label binarizer. OvO pairwise updates preserve the
  pinned row-only behavior. Components that check width can reject an update
  after a multiclass batch fit, which trained them on smaller kernel slices.
- **Input scope.** Keep sparse X and sparse indicator storage tracked in the
  maintainer's separate sparsity work. Named inputs currently use the native
  numeric table schema. Broader input tags or missing-value coverage should
  use a NaN-capable production child and verify fit and inference against
  `sklearn/tests/test_multiclass.py::test_support_missing_values`.
- **Runtime adaptations.** Joblib backends and context, process-wide Python
  warnings, reflection, dynamic availability and sklearn pickle require
  platform-level functionality. Native threads, warning records, typed
  capabilities, and opt-in schemas cover the corresponding native use cases.

## Implementation PR #159

[PR 159](https://github.com/idlab-discover/moxie/pull/159) was open when
reviewed. Its head `47f5346c` is the KNN patch. The PR body describes a
later tree patch and rebased KNN commit. The live PR diff and Git diff from
the merge base with `19b19e5c` both showed the KNN patch across 12 files.

- `git range-diff e0df661..47f5346c 863c0b18^..863c0b18` identifies the same
  KNN patch on main. The rebased commit `b448f0f0` is also patch-equivalent.
  `families/neighbors/algorithms/knn/src/moxie/neighbors/_classification.mojo`,
  `families/neighbors/algorithms/nearest/src/moxie/neighbors/_unsupervised.mojo`
  and `families/neighbors/shared/query_engine/src/moxie/neighbors/_query_engine.mojo`
  provide the fitted copy support.
  [`positive_probability`](../src/moxie/_multiclass_binary.mojo) accepts one
  Float64 binary probability matrix in a list. `test_knn_component.mojo`
  and `production_parity.py --group knn` exercise it. Main also has the
  later pairwise KNN capability and regression test. Preserve them.
- `git range-diff 0b5587f^..0b5587f 9b9eb910^..9b9eb910` identifies the
  same tree patch on main. `src/moxie/tree/_classes.mojo` and
  `src/moxie/tree/_records.mojo` support fitted copying and direct tree
  composition. `test_tree_component.mojo`, `production_parity.py --group tree`
  and the overview notebook use the native tree.
- Both patches had concrete equivalents and no unique work to salvage.
  During finalization the coordinator reconciled the PR in `1aff614f` with
  both parent histories and an unchanged first-parent tree. GitHub now reports
  the PR merged, and the head is an ancestor of the observed main
  `379d2371`. There is no remaining administrative closure action for PR 159.
  The ticket worktree was clean at `38f67223`, which was already an ancestor
  of the starting main and provides OvO grouped fit and parity.

## Validation record

Rerun on the finalization worktree, based on `19b19e5c`, with live private
assembly, Mojo 1.0.0, MAX 26.5.0 and `--fp-mode=contract=off`. The existing
locked environment supplied the compiler and the locked Snappy file. A copy
of that file in the worktree satisfies the assembler's relative asset path.
Parity used the pinned local oracle. Its checkout was clean.

| Fresh check | Result |
| --- | --- |
| `test_tree_component.mojo`, `test_knn_component.mojo` and `production_parity.py --group tree/knn` | Native contracts passed, including copy/clone, lifecycle, KNN probability shape and KNN pairwise routing. 48 tree and 48 KNN cases passed. Tree responses were exact. Maximum KNN response error was `1.73e-8` for Float32 distance weighting. No codeword tie discrepancy in either group. |
| `test_concrete_adapters.mojo`, `test_composition.mojo` | Concrete CV, clone, Pipeline class forwarding, CV and nested GridSearchCV passed. |
| `test_public.mojo` and `multiclass_checks.ownership/isolated` | Public and isolated consumer contracts passed. Ordered classes cover numeric and string labels, multilabel column indices, unfitted errors and owned numeric snapshots. |
| `string_labels_parity.py`, `production_parity.py --group logistic` | 98 string and 24 logistic cases passed, with exact class order. The logistic fixtures stayed within the runner's solver tolerances. |
| `test_ovr_grouped_fit.mojo` and `ovr_grouped_fit_parity.py` | Grouped, joint and Pipeline fits passed. 108 predictions matched exactly and max probability error was `3.87e-8`. |
| `test_ovo_grouped_fit.mojo` and `ovo_grouped_fit_parity.py` | Grouped, joint and Pipeline fits passed. 108 predictions matched exactly. Max decision and child probability errors were `1.85e-8` and `6.48e-8`. |
| `test_output_code_grouped_fit.mojo` and `output_code_grouped_fit_parity.py` | Grouped, joint and Pipeline fits passed, with exact class order, codebooks and all 108 predictions. 324 child probabilities passed the `1e-7` absolute bound, with max error `3.63e-8`. Native assertions covered failed-refit retention, names, clone and typed metadata rejection. |
| `test_ovr_partial_fit.mojo`, `test_ovo_partial_fit.mojo`, `test_pairwise.mojo` | All 16 native checks passed, including OvR multilabel transitions, OvO pair lifecycle and row-only pairwise updates. |
| `output_code_parity.py` | All 99 core cases passed, covering seeded and default codebooks, constants, responses, labels and scores. |
| OutputCode weight regressions and archive contract | `test_output_code_metadata.mojo` and `test_output_code_nested_fit.mojo` passed pinned parity for 11 production metadata checkpoints and 2 nested fits. `test_output_code_serialization.mojo` passed fitted/unfitted, typed-label and invalid-state checks. |
| [Overview notebook](../notebooks/multiclass/plot_multiclass_overview.ipynb) | Executed a private copy. All 14 comparisons passed, including every tuned fold score. Installed reference modules for multiclass, tree, datasets and model selection matched the pinned local Python source. |

The October verification report and November ticket delivery reports are
historical evidence for the broader suite, compile-fail matrix, other
production component groups and the other gallery notebooks. Those checks
were outside this scoped rerun. Rerun the corresponding entries in the API
table before changing those capabilities. The family-only entry points are
documented in the [multiclass build guide](../docs/multiclass/README.md).
