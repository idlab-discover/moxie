# Model selection API coverage

Tracker #3 audited from Moxie `ef911e56` against the clean local scikit-learn
1.10.dev0 checkout at `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
The inventory is the 35 names in `sklearn/model_selection/__init__.py::__all__`
at that revision, including the two experimental searches. The
[family and child manifests](../families/model_selection/DEPENDENCIES.json)
route 33 names to native dense implementations or traits and two to explicit
raising declarations.
The [family guide](../families/model_selection/README.md) describes the assembled
`moxie.model_selection` namespace. The October verification and November
delivery reports are historical evidence. The table identifies checked-in
fixtures. The scoped reruns and fixes follow the API inventory.

## Source and test locations

| Key | Current owner source | Contract and parity fixture directory |
| --- | --- | --- |
| S | [`_split.mojo`](../families/model_selection/algorithms/splitters/src/moxie/model_selection/_split.mojo), [`_indices.mojo`](../families/model_selection/src/moxie/model_selection/_indices.mojo) | [splitter tests](../families/model_selection/algorithms/splitters/tests) |
| C | [`_search_parameters.mojo`](../families/model_selection/algorithms/search/src/moxie/model_selection/_search_parameters.mojo) | [search tests](../families/model_selection/algorithms/search/tests) |
| H | [`_search.mojo`](../families/model_selection/algorithms/search/src/moxie/model_selection/_search.mojo) | [search tests](../families/model_selection/algorithms/search/tests) |
| V | [`_validation.mojo`](../families/model_selection/algorithms/validation/src/moxie/model_selection/_validation.mojo) | [validation tests](../families/model_selection/algorithms/validation/tests) |
| D | [`_plot.mojo`](../families/model_selection/algorithms/validation/src/moxie/model_selection/_plot.mojo) | [validation tests](../families/model_selection/algorithms/validation/tests) |
| T | [`_classification_threshold.mojo`](../families/model_selection/src/moxie/model_selection/_classification_threshold.mojo) | [family tests](../families/model_selection/tests) |
| U | [`_api.mojo`](../families/model_selection/src/moxie/model_selection/_api.mojo) | [family tests](../families/model_selection/tests) |

## Public API

“Native” means an implemented algorithm with the scope below. “Adapted” marks a
substantive typed-interface difference covered by the cited fixture. “Partial”
marks an additional substantive missing capability. Every concrete splitter has
`split` and `get_n_splits`. S/`parity.py` compares exact fold indices and order.

| Public name | Status and current behavior | Source and checked-in evidence |
| --- | --- | --- |
| `BaseCrossValidator` | Adapted. Trait over `CrossValidator` with typed cursor and integer sample count. | S, `contracts.mojo`, `complete_contracts.mojo` |
| `BaseShuffleSplit` | Adapted. Trait with concrete shuffle implementations. | S, `complete_contracts.mojo`, `parity.py` |
| `FixedThresholdClassifier` | Partial. Dense binary fit, explicit or automatic cutoff, fitted class order, probability/decision dispatch and delegated responses. The routing hooks carry typed fit weights. Arbitrary estimator metadata needs a wider routing contract. | T, `test_threshold_fit.mojo`, `threshold_fit_parity.py`, [fixed threshold composition](../tests/frozen/test_fixed_threshold.mojo) |
| `GridSearchCV` | Partial. Fluent fit, typed results, refit selection, fitted class/count accessors and conditional inference delegation. Search-level input feature names and Python callbacks remain open. | H, `fluent.mojo`, `required_metadata.mojo`, `search.mojo`, `search_edges.mojo`, `search_parity.py`, `class_metadata/runner.mojo` |
| `GroupKFold` | Native. Five folds by default, optional group shuffling. | S, `parity.py`, `labels.mojo` |
| `GroupShuffleSplit` | Native. Five draws, default test fraction 0.2. | S, `parity.py`, `labels.mojo` |
| `HalvingGridSearchCV` | Unsupported. Constructor raises. No resource scheduling or survivor selection. | U, `test_deferred.mojo` |
| `HalvingRandomSearchCV` | Unsupported. Constructor raises. No resource-driven sampling or successive rounds. | U, `test_deferred.mojo` |
| `KFold` | Native. Five unshuffled folds by default, seeded shuffle supported. | S, `parity.py`, `contracts.mojo` |
| `LearningCurveDisplay` | Adapted. `from_estimator` and in-place `plot` create typed artists and SVG `figure_`. Requires two x values. Python axes and arbitrary plot kwargs require a plotting binding. | D, `displays.mojo`, `displays_estimator.mojo`, `incremental_display_parity.py` |
| `LeaveOneGroupOut` | Native. Groups held out in encoded label order. | S, `parity.py`, `labels.mojo` |
| `LeaveOneOut` | Native. One row held out at a time. | S, `parity.py`, `complete_contracts.mojo` |
| `LeavePGroupsOut` | Native. Combinations of `n_groups` groups. | S, `parity.py`, `complete_contracts.mojo` |
| `LeavePOut` | Native. Combinations of `p` rows. | S, `parity.py`, `complete_contracts.mojo` |
| `ParameterGrid` | Adapted. Typed dictionaries, multiple subgrids, deterministic indexing and traversal. Each grid has a single value type because entries are statically typed. | C, `candidates.mojo`, `parity.py` |
| `ParameterSampler` | Adapted. List-only sampling without replacement; typed distributions can provide native draws with replacement. Python/SciPy distribution objects require a binding. | C, `candidates.mojo`, `parity.py` |
| `PredefinedSplit` | Native. `test_fold` with -1 for always-training rows. | S, `parity.py`, `complete_contracts.mojo` |
| `RandomizedSearchCV` | Partial. Grid-search lifecycle and limits plus typed sampling, default `n_iter=10`, seeded or application-owned RNG. | H, `fluent.mojo`, `fit_time_cv.mojo`, `search_parity.py`, `svc/iris_search.mojo` |
| `RepeatedKFold` | Adapted. Defaults to five folds and ten repetitions. Random folds are materialized before cursor traversal. | S, `parity.py`, `complete_contracts.mojo` |
| `RepeatedStratifiedKFold` | Adapted. Same repetition semantics with class proportions. | S, `parity.py`, `labels.mojo` |
| `ShuffleSplit` | Native. Ten draws by default, test fraction 0.1. `SplitSize` distinguishes integer and fractional sizes. | S, `parity.py`, `edges.mojo` |
| `StratifiedGroupKFold` | Native. Preserves groups and balances class proportions with optional seeded shuffle. | S, `parity.py`, `labels.mojo` |
| `StratifiedKFold` | Native. Balances class proportions with optional seeded shuffle. | S, `parity.py`, `labels.mojo` |
| `StratifiedShuffleSplit` | Native. Ten draws by default, test fraction 0.1. | S, `parity.py`, `edges.mojo` |
| `TimeSeriesSplit` | Native. Five folds by default with gap and optional test/max train sizes. | S, `parity.py`, `edges.mojo` |
| `TunedThresholdClassifierCV` | Partial. Dense binary threshold selection with integer/default CV, fractional holdout, prefit, explicit folds or typed splitters. Retains selected cutoff, fitted estimator and optional curve. Groups use a dedicated argument because splitters have no named group request. | T, `test_threshold_fit.mojo`, `threshold_fit_parity.py`, `test_threshold_curve.mojo`, `threshold_curve_parity.py`, `test_threshold_selection.mojo`, `threshold_selection_parity.py` |
| `ValidationCurveDisplay` | Adapted. Typed SVG display and artist data. Requires numeric x coordinates and two values. Python axes/kwargs require a binding. | D, `displays.mojo`, `displays_estimator.mojo`, `incremental_display_parity.py` |
| `check_cv` | Adapted. Tagged integer/default result, ownership transfer of a concrete splitter or copied iterable folds. Selects stratification for supported classification targets. | S, `parity.py`, `complete_contracts.mojo` |
| `cross_val_predict` | Adapted. Restores row order and aligns class responses. A class-response adapter supplies probability, log-probability and decision results. Test folds must partition rows. | V, `prediction.mojo`, `prediction_lifecycle.mojo`, `prediction_parity.py`, [dense composition](../tests/pipeline/test_dense_cross_val_predict.mojo) |
| `cross_val_score` | Adapted. Serial Float64 fold scores with explicit or default/named typed scoring. | V, `evaluation.mojo`, `named_classification_scoring.mojo`, `parity.py`, `splitter_cv_parity.py` |
| `cross_validate` | Adapted. Typed scores, optional train scores, estimators and indices; named scoring lists and typed error policy. | V, `evaluation.mojo`, `lifecycle.mojo`, `named_classification_scoring.mojo`, `parity.py` |
| `learning_curve` | Adapted. Typed size-by-fold scores, reference default fractions, optional timing results and opt-in incremental adapter. | V, `learning.mojo`, `learning_lifecycle.mojo`, `learning_parity.py`, `incremental_display_parity.py` |
| `permutation_test_score` | Adapted. Typed observed/null/p-value result, group-constrained target permutation and regenerable splitters. | V, `permutation.mojo`, `permutation_lifecycle.mojo`, `permutation_parity.py`, `permutation_svc.mojo` |
| `train_test_split` | Adapted. One through four positional rank-one/two dense arrays, homogeneous collections of arbitrary length, or a reusable partition for mixed-dtype arrays and typed lists. Also has a two-input String-list target overload. Higher ranks, sparse inputs and Python containers require additional indexing contracts. | S, `complete_contracts.mojo`, `parity.py`, `train_test_split_collection.mojo`, `train_test_split_collection_parity.py` |
| `validation_curve` | Adapted. Typed single-parameter updates, returns train/test parameter-by-fold arrays. | V, `curves.mojo`, `curve_lifecycle.mojo`, `curve_parity.py` |

## Tracker #3 disposition

| Part | Disposition against current source | Remaining action |
| --- | --- | --- |
| 1. Pipeline and nested search | Integrated. [`BaseEstimator.Params`](../src/moxie/base.mojo) now carries copy and deinit bounds. Both searches are usable in concrete scorers. [Pipeline under CV and search](../tests/pipeline/test_pipeline_model_selection.mojo), [search as a Pipeline step](../tests/pipeline/test_nested_search.mojo), and [nested PCA/SVC](../tests/pipeline/test_nested_pca.mojo) have a [pinned oracle](../tests/pipeline/composition_parity.py). H/`svc/iris_search.mojo` also exercises nested SVC. | Keep these concrete instantiations in the locked-toolchain checks. The October expect-fail result is historical. The [current Iris notebook](../notebooks/model_selection/plot_nested_cross_validation_iris.ipynb) uses direct nested CV after `b2b284da`. |
| 2. Fluent fit | Integrated. Both searches return mutable borrows. Defaultable metadata enables `fit(X, y)` and `SupervisedEstimator` conformance. H/`fluent.mojo` and `required_metadata.mojo` exercise both branches. | Metadata with required construction stays explicit because there is no valid universal empty value. Use the typed overload and supply both fit and score metadata. |
| 3. Adapters and scorers | Integrated for common dense use. Public `select_rows`, `DenseSupervisedAdapter`, `DenseUnsupervisedAdapter`, and `DenseUnsupervisedSearchAdapter`. [Scorer factory](../families/model_selection/src/moxie/model_selection/_scorer_factory.mojo), [classification scorers](../families/model_selection/src/moxie/model_selection/_classification_scoring.mojo) and [evaluation scorers](../families/model_selection/src/moxie/model_selection/_evaluation.mojo) supply estimator scoring, typed/named classification metrics and common negated regression losses. See H/`dense_adapter.mojo`, `dense_named_scoring.mojo`, V/`named_classification_scoring.mojo`, and `neg_mean_squared_error_parity.py`. | Extend named scorers through typed factories after the requisite response/metadata capability exists. The supervised adapter defaults to five unshuffled folds and stratifies binary or multiclass targets for classifiers. |
| 4. Fit-time CV | Integrated. Concrete splitters or materialized folds work across search, CV, curves, permutation and displays. Search supports a constructor-owned splitter with the matching adapter; fit-time calls can take groups and a split target. See H/`fit_time_cv.mojo`, `fit_time_cv_parity.py`, V/`splitter_cv.mojo`, `splitter_cv_parity.py`, `displays_estimator.mojo`. | Keep explicit groups/target representations. Additional routing aliases require a typed fit/splitter routing contract. |
| 5. Threshold classifiers | Both integrated for dense binary classification. [Fixed threshold](../families/model_selection/docs/fixed-threshold.md) and [tuned threshold](../families/model_selection/docs/tuned-threshold.md) describe supported targets, positive labels, response availability, holdout/prefit and weighted paths. Tuned scorer weights can use `score_weights=` or a named request via `set_tuning_score_request`. T tests above plus [Pipeline/search response parity](../tests/pipeline/threshold_probability_parity.py) cover real estimators. | Splitter groups use `groups=` because the splitter interface has no named group request. Reuse the shared `GroupsRequest` value type when a splitter request contract is added. Expand the objective catalog with response-specific oracle tests. |
| 6. Successive halving | Open for both names. The scaffold's `NotImplementedError` is intentional and contract-tested. | Add resource bounds and allocation schedule, deterministic candidate reduction and iteration/resource result columns on the search core. Cover grid and randomized scheduling, rank ties, aggressive elimination, invalid resources, refit and prediction against `_search_successive_halving.py`. |
| 7a. Multiple arrays | Integrated. S/`train_test_split_collection.mojo` and its parity fixture cover collections and reusable typed partitions. | More than four heterogeneously typed arrays use the partition API to preserve static result types. |
| 7b. Search attributes | Integrated for `ClassifierClasses` / `InputFeatureCount` estimators. H/`class_metadata/runner.mojo` and `search_parity.py --class-metadata` check string class order, feature count and refit predictions. | Search-level feature names need capability-based forwarding for labeled inputs. Read other learned values on the refitted estimator. |
| 7c. Real estimators | SVC search and permutation oracle fixtures are present at H/`svc/iris_search.mojo`, H/`svc_search_parity.py` and V/`permutation_svc.mojo`, V/`permutation_parity.py`. The latter includes SVC-only reference commands. | Retain real-estimator tests alongside Dummy fixtures. Test evidence is scenario-specific, including exact folds/ranks/labels and tolerances for floating calculations. |
| 7d. Performance | Outside this assignment. No performance work or claim. | The original tracker item can be owned independently. |

## Shared limits and follow-ups

- Splitters consume sample counts and typed label vectors, and return owned index
  pairs through native cursors. Boolean and Int32 now use the same public
  `SplitLabels` path as floating and String labels. Rank-two Float32
  stratification remains unsupported because NumPy and Mojo format those row
  keys differently. A compatible formatter needs exact-order tests over
  exponent switches, ties and signed zeros. Reference warning conditions can
  still produce valid folds. Object/mixed/nullable labels and process-global
  RNG state lack native counterparts. Supply a seed or mutable `RandomState`
  when the operation shuffles. See the [splitter scope](../families/model_selection/algorithms/splitters/docs/scope.md).
- Dense/scalar and class-aligned CV outputs depend on the adapter's statically
  typed capabilities. The family has no sparse indexing or sparse response
  assembly path. Future sparse support needs representation-preserving row and
  pairwise selection, partition reassembly, and no-densification tests.
- Search results are owned typed snapshots, with Int64 ranks and optional
  parameter cells instead of Python masked arrays. Fit/scoring diagnostics are
  attached to typed results. Parallel jobs, Python callbacks, warnings and
  arbitrary dynamic keyword routing require separate runtime contracts.
  Named metadata routing exists for opted-in typed adapters.
- Thresholds currently require binary classifiers and typed responses. Sparse
  inputs require matching estimator/adapter storage. Dynamic scorers outside
  the typed name set require a typed callback. See the two threshold guides
  for constructor and capability constraints.
- A one-point curve or a categorical validation parameter needs native SVG
  axis handling. The current displays require a numeric range with at least
  two values. Add singleton-domain and categorical-label tests before
  extending the display contract.
- The [integration provenance](../families/model_selection/VALIDATION.json)
  records the original check run, when threshold exports still raised.
  Current threshold scope and runner behavior are in the family guide and the
  reruns below.

## Scoped reruns

Live family, child and root manifests were assembled with the existing locked
Mojo 1.0.0 (`ed45d567`) / MAX 26.5.0 environment. The inventory was checked
against all 35 reference names, the generated public namespace and the linked
paths. The candidate, splitter, search, validation and composition harnesses
execute pinned reference bodies. Search/validation composition uses the locked
sklearn 1.9.1 wheel for support infrastructure. Threshold parity uses the
verified pinned Python overlay.

| Commands and fixtures | Result |
| --- | --- |
| `python families/model_selection/tools/check.py test` | Passed package precompiles, standalone contracts, root-assembled threshold fixtures, both isolated consumer probes and negative checks. Integrated fixtures use the root manifest for estimator dependencies. Threshold selection uses the same constant-folding workaround as curve contracts for Mojo 1.0 masked gather. |
| S/`parity.py`, native `labels`, `contracts`, `complete_contracts`, `edges` and `select_rows` | 440 cases, 1,519 exact folds and three reference error cases. Boolean and Int32 exercise direct splitter calls, grouping, dispatch, stratification and rank-two shuffle labels. |
| S/`train_test_split_collection_parity.py` with `train_test_split_collection.mojo` | 17 cases, 152 exact outputs. Includes reused partitions across six array dtypes/inputs and a String list, ordered/stratified results and successive draws from one stream. Native assertions check sample counts and copying. |
| H/`candidates.mojo` and `parity.py` | 59 cases, 998 exact candidates and 54 exact subsequent RNG words. |
| H/`search_parity.py --fit-time-cv` and `--class-metadata`; V/`parity.py --splitter-cv-only` | Six search fits with stored and fit-time splitters, 12 exact class/count/prediction comparisons, and six exact validation folds plus 18 scores within `1e-13`. |
| H/`search_parity.py --svc-only` and [composition parity](../tests/pipeline/composition_parity.py) | 30 Iris grid searches, 120 outer fold scores, seeded randomized search and refit predictions/support/decision values. Pipeline CV/search, nested search, PCA/SVC and search as a Pipeline step passed. |
| V/`parity.py --svc-permutations-only` | Iris and noise, 1,001 observed/null scores per case within `1e-15` and both exact p-values. |
| V/`parity.py --predictions-only` and `--curves-only` | 628 prediction cells, 248 validation-curve scores and 394 learning-curve scores. Class labels, curve order, sizes and RNG checks are exact. Floating-point comparisons use up to `1e-12` relative and absolute tolerance. |
| V/`parity.py --display-factories-only` | 44 train/test score cells within `1e-12`; the comparison covers factory data, with native SVG separate from Python rendering. |
| T/`threshold_fit_parity.py`, `threshold_curve_parity.py`, `threshold_selection_parity.py`, and [fixed-threshold oracle](../tests/frozen/compare_fixed_threshold.py) | Public tuned cutoffs, curves, fitted responses and predictions matched, including named weighting. 46 curve values, 159 threshold-selection values and 52 exact fixed-threshold comparisons passed. The fit oracle allows `2e-12` for Float64 rounding and `2e-6` for the Float32 hard-label log-loss path. |
| `python families/model_selection/tools/completeness.py` | Expected exit 1 listing only `HalvingGridSearchCV` and `HalvingRandomSearchCV`. |

The reruns cover the changed public splitter paths and representative
compositions. The gallery notebooks and the aggregate all-child parity driver
are historical evidence in this audit. Scorer names, metadata types and
estimator combinations outside the cited fixtures remain unverified
because the typed overloads are instantiated per capability and type.

## PR and interrupted checkout

The supplied open implementation PR list was empty. There are no PR diffs to
salvage or closure actions in this assignment. The read-only
`moxie-ticket-03` checkout had a clean tracked tree and no unignored untracked
files. Its detached tip `998349e8` (tuned-threshold scorer weights) is an ancestor
of the audited HEAD. A prebuilt oracle overlay was copied from its ignored
builds into this worktree for threshold parity. All 674 overlapping Python
files were byte-identical to the pinned checkout. The November 03-001 through
03-057 reports carry “partial” round status and point to integrated work on
parts 1–5 and 7.
They do not establish coverage of halving or a rerun against the audited HEAD.
