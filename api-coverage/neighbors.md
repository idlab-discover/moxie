# Neighbors API coverage

Source baseline: Moxie main `379d2371`. The reference is local scikit-learn
1.10.dev0 at `4358542a1bd39af2e7e1cbace8b9fed067473c5b`, including
`sklearn/neighbors/__init__.py::__all__` and inherited APIs in
`sklearn/neighbors/_base.py`, `_binary_tree.pxi.tp`, and `sklearn/base.py`.
The [live family manifest](../families/neighbors/DEPENDENCIES.json) assembles
twelve of the eighteen public names. The raising inventory in `_api.mojo` and
`_trees_api.mojo` is excluded from assembly. Coverage is for dense use within the
listed limits.

## Public API

Paths in the table are relative to [families/neighbors](../families/neighbors/).
`A` means `algorithms/<owner>/src/moxie/neighbors/`, `T` means
`shared/spatial_trees/src/moxie/neighbors/`, and test files are under `tests/`.
The test column identifies coverage present in the tree. Reruns are identified
below.

| Pinned public name | Current API and disposition | Implementation and tests |
| --- | --- | --- |
| `NearestNeighbors` | Partial. Dense `fit`, `kneighbors`, `radius_neighbors`, precomputed distances, backend selection, and fitted inspection. Graph methods need CSR. Pinned `fit` can accept a fitted neighbors object or spatial tree. Mojo `fit` takes an NDArray, so a typed fitted-input overload and state/ownership tests would be needed. | A/nearest `_unsupervised.mojo`. `test_estimators.mojo`, `test_callable_metrics.mojo`, `parity_callable_metrics.py`, `test_kdtree.mojo`, `test_balltree.mojo`. |
| `KNeighborsClassifier` | Partial. Dense `fit`, `kneighbors`, `predict`, `predict_proba`, weighted accuracy and pairwise precomputed input. Typed labels and per-output probability list. Graph method needs CSR. | A/knn `_classification.mojo`, `_classification_targets.mojo`, `_supervised.mojo`. `test_estimators.mojo`, `test_general_labels.mojo`, `parity_general_labels.py`, `parity_estimators.py`, `parity_end_to_end.py`. |
| `KNeighborsRegressor` | Partial. Dense `fit`, `kneighbors`, `predict`, weighted R², single/multioutput and fitted copy. Dense precomputed query supported. Graph method needs CSR. | A/knn `_regression.mojo`, `_supervised.mojo`. `test_estimators.mojo`, `parity_estimators.py`, `parity_end_to_end.py`. |
| `RadiusNeighborsClassifier` | Partial. Dense `fit`, `radius_neighbors`, `predict`, `predict_proba`, weighted accuracy and configurable outlier labels. Graph method needs CSR. The end-to-end fixture uses a resolved explicit label because the pinned `most_frequent` fast path has inconsistent behavior. Compare that option separately across backend and label types before claiming exact oracle parity. | A/radius `_radius_classification.mojo`. A/knn `_classification_targets.mojo`, `_supervised.mojo`. `test_estimators.mojo`, `test_general_labels.mojo`, `parity_estimators.py`, `parity_general_labels.py`, `parity_end_to_end.py`. |
| `RadiusNeighborsRegressor` | Partial. Dense `fit`, `radius_neighbors`, `predict` with NaN for empty neighborhoods and weighted R². Graph method needs CSR. | A/radius `_radius_regression.mojo`. A/knn `_supervised.mojo`. `test_estimators.mojo`, `parity_estimators.py`, `parity_end_to_end.py`. |
| `LocalOutlierFactor` | Partial. Dense `fit`, `kneighbors`, outlier-mode `fit_predict`, novelty-mode `predict`, `score_samples`, `decision_function`, and fit-warning records. `kneighbors_graph` needs CSR. Runtime gates on concrete methods replace Python's dynamic availability. | A/lof `_lof.mojo`. `test_lof.mojo`, `parity_lof.py`, `parity_end_to_end.py`. |
| `KernelDensity` | Partial. Dense weighted `fit` and typed fit-weight requests, `score_samples`, summed `score`, six kernels, both trees, numeric and rule bandwidths, and seeded/default-stream Gaussian and tophat sampling. Other kernels also lack sampling in sklearn. `sample(0)` currently raises although the pinned reference returns a shaped empty matrix. | A/density `_kde.mojo`, `_kde_sampling.mojo`. `test_kde.mojo`, `test_kde_sampling.mojo`, `parity_kde.py`, `parity_kde_sampling.py`, `parity_end_to_end.py`. |
| `NearestCentroid` | Partial. Dense `fit`, `predict`, weighted accuracy, both metrics, shrinkage and priors. Concrete Euclidean `decision_function`, `predict_proba`, and `predict_log_proba` exist, but generic callers cannot discover them through the shared traits. Sparse Euclidean fit needs a separate sparse reduction path. | A/centroid `_nearest_centroid.mojo`. `test_centroid.mojo`, `parity_centroid.py`. |
| `NeighborhoodComponentsAnalysis` | Partial. Dense `fit`, `transform`, `fit_transform`, `get_feature_names_out`, all initializers, warm starts, and native callbacks. `set_output` needs a labeled output provider. Native Float64 SVD and optimization can select different bases or trajectories on ill-conditioned cases. Add adversarial objective/gradient and transformed-distance comparisons before widening numerical claims. No response classifier is part of the pinned class. | A/nca `_nca.mojo`, `_nca_lbfgs.mojo`. `test_nca.mojo`, `test_nca_solver.mojo`, `parity_nca.py`, `parity_nca_solver.py`. |
| `KDTree` | Partial. Dense construction, `query`, `query_radius`, `kernel_density`, `two_point_correlation`, arrays and counters, and `valid_metrics`. Requires rank-two buffers and p ≥ 1 for Minkowski. Leading batch axes need metadata/shape handling, and p < 1 would require a separately validated non-pruning path. | T `_kd_tree.mojo`, `_tree_engine.mojo`. `test_kdtree.mojo`, `evaluate_kdtree.mojo`, `parity_kdtree.py`. |
| `BallTree` | Partial. Same methods as KDTree, plus native callable metrics and the BallTree metric set. Degenerate Dice/Sokal–Sneath distances raise instead of producing the pinned tree's NaNs. Resolving this needs an explicit NaN ranking and radius-membership contract with backend fixtures. Rank-two and Minkowski limits also apply. | T `_ball_tree.mojo`, `_tree_engine.mojo`, `_metrics.mojo`. `test_balltree.mojo`, `evaluate_balltree.mojo`, `parity_balltree.py`, `parity_callable_metrics.py`. |
| `VALID_METRICS` | Adapted. Typed read-only registry with `brute`, `kd_tree`, `ball_tree` keys and owned name lists. Entries describe names, with backend-specific restrictions on parameters and input domains. Python callables and dictionary mutation have no native equivalent. | T `_metrics.mojo`. `test_balltree.mojo`, `parity_balltree.py`. |
| `VALID_METRICS_SPARSE` | Deferred. Sparse metric dispatch is outside the maintained family slice. Add after validating CSR feature and precomputed paths. | Reference `sklearn/neighbors/_base.py`. Negative import in `tests/compile_fail/sparse_neighbors.mojo`. |
| `KNeighborsTransformer` | Deferred. Requires CSR output, including explicit zero-distance entries and the fitted training-query conventions. Start with graph construction and pinned `test_graph.py` cases. | Reference `sklearn/neighbors/_graph.py`. See the family export manifest. |
| `RadiusNeighborsTransformer` | Deferred. Requires CSR radius output, empty rows and stored zeros. Validate self-inclusion, row sorting and transformer use in a pipeline. | Reference `sklearn/neighbors/_graph.py`. See the family export manifest. |
| `kneighbors_graph` | Deferred. Function and estimator methods need a CSR graph builder supporting indices and explicit zero entries in distance mode. | Reference `sklearn/neighbors/_graph.py` and `_base.py`. See the family export manifest. |
| `radius_neighbors_graph` | Deferred. Function and estimator methods need CSR output with ragged rows, empty rows and explicit distances. | Reference `sklearn/neighbors/_graph.py` and `_base.py`. See the family export manifest. |
| `sort_graph_by_row_values` | Deferred. Requires CSR row-value permutations preserving paired indices and stable ties. | Reference `sklearn/neighbors/_base.py`. See the family export manifest. |

### Methods, state and ergonomics shared across rows

- Estimators use compile-time Float32/Float64 NuMojo inputs, borrow-returning
  `fit` and `set_params`, owned typed `get_params`, and an unfitted clone. The
  typed Params form can reset optional fields when omitted keyword values mean
  “leave unchanged.” LOF has the explicit `contamination_auto=True` keyword.
  Typed metric overrides are full configurations, and stored native callback
  types are fixed at compile time. Native custom weights must be finite,
  nonnegative and shape preserving. See [estimators](../families/neighbors/docs/estimators.md),
  `test_estimators.mojo`, `test_callable_metrics.mojo`, and `test_lof.mojo`.
- `TopKResult` contains flat indices and optional distances; `RadiusResult`
  adds ragged offsets. Omitting X excludes the row's own training index.
  Explicit `kneighbors(X)` borrows arrays. Estimator radius queries still use
  an Optional array argument. Distances retain feature dtype for both result
  records, including Float32. Classifiers use typed labels and ordered
  per-output classes, and LOF emits floating ±1 labels. Radius warning text is
  sent to stderr using native label formatting. sklearn warning capture and
  process filters are Python behaviors.
- Inspectable fitted attributes include nearest-query `effective_metric_`,
  `effective_metric_params_`, `n_features_in_`, `n_samples_fit_`;
  classifier `classes_`, `outputs_2d_`; radius classifier `outlier_label_`;
  LOF `negative_outlier_factor_`, `n_neighbors_`, `offset_`;
  KDE `tree_`, `bandwidth_`; centroid `classes_`, `centroids_`,
  `within_class_std_dev_`, `deviations_`, `class_prior_`; and NCA
  `components_`, `n_iter_`, `n_features_in_`, `random_state_`.
  Trees expose owned inspection arrays and native counters. Counter totals
  vary with traversal. Python pickle/joblib and native family schemas are
  absent. Use the shared opt-in serialization contract if persistence is needed.
- The dense estimators take positional feature arrays, so they lack
  `feature_names_in_` and named-column validation. Add typed table adapters
  and schema checks to support named input. Shared score metadata request
  traits are not implemented here. Pass weights directly to the applicable
  `score` methods. KDE implements the typed fit request and snapshot; full
  Python metadata/reflection APIs remain outside the [shared contract](../docs/interfaces.md).
- Metric and domain restrictions are in the [query engine](../families/neighbors/shared/query_engine/docs/scope.md),
  [KDTree](../families/neighbors/docs/kdtree.md), and [BallTree](../families/neighbors/docs/balltree.md)
  guides. In particular, omitted V/VI inference is confined to brute self
  queries and requires valid inputs. `n_jobs` is stored and validated as a
  serial hint. No scheduling behavior is claimed for the family.
- Broader numerical edges, fit-from-fitted inputs, backend-specific ties,
  Python scorer/reflection behavior, and original estimator-check compatibility
  remain unverified. The current fixtures sample particular shapes, metrics,
  and label domains. Use the pinned test bodies and add targeted public-entry
  cases for each expanded contract.

## Tracker #10 disposition

| Part | Disposition against current main | Follow-up |
| --- | --- | --- |
| 1. Sparse graphs and transformers | Explicit maintainer deferral. Names and estimator graph methods are absent. A compile-fail probe checks the sparse export boundary. | Keep under the separate local sparsity backlog (`../moxie-sparsity/sources/pr-10.md`). Implement CSR graph contracts before transformer and manifold integration. |
| 2. Search / CV over Pipeline | Addressed for the requested typed dense composition. `89bb21ef` updates [plot_classification](../notebooks/neighbors/plot_classification.ipynb) to grid-search the full StandardScaler → KNeighborsClassifier pipeline on raw folds using `EstimatorScore`; it removes the expected compiler failure. `BaseEstimator.Params` now requires Copyable and Deinitable. Notebook execution is historical here. | Typed grid/scorer adapters and numeric encoding of string choices are still needed. Extend evidence in the owning model-selection API when general adapters or other compositions are added. |
| 3. Float32 storage/query dtype | Addressed for KDTree and BallTree density and log density, which return Float64 via `d8d7293f`. Both native tree contracts and `parity_kdtree.py` / `parity_balltree.py` check the Float32 path. Float32 tree storage, bounds and query distances remain a documented native adaptation. | Any public switch to reference Float64 distances/storage requires API migration and caller review, including LOF's feature-dtype scores. |
| 4. Equidistant neighbors | Retained deterministic lower-index ties. Pinned backend tie selection is unspecified and can differ at the k-th boundary. Existing fixtures distinguish tied from untied rows. | Keep explicit tie fixtures. Backend-specific tie replication would require a new contract and per-backend heap evidence. |
| 5. Float64 transcendental precision | Family fixes are landed. `6136ee90` covers KDE/tree/centroid exp/log. `eb5ecbb0` covers the tophat radius root with tightened parity, and `_special.gammainc` consumes Numax Float64 exp/log. `6599ed0e` wires shared `pow_float64` into arbitrary Minkowski powers. The shared lint is `tools/check_std_math_precision.py`. | Precision beyond bounded gamma and metric fixtures requires targeted tests with the respective numerical owners. The shared lint and general-power parity were not rerun here. |
| 6. Notebook loader (1, 1) | Addressed at its owner by `a7e52cca` in `notebooks/_support/moxie_nb_io.mojo`. The [KDE notebook](../notebooks/neighbors/plot_kde_1d.ipynb) now loads that fixture directly. | Notebook execution is historical. Keep singleton-shape coverage in notebook support. |
| 7. Smaller items | `d6c6eab1` adds borrowed `kneighbors(X)`, removes classifier-only regressor state and adds positive LOF auto-reset flag; `test_estimators.mojo` and `test_lof.mojo` exercise these paths. `7c4e2adc` records LOF fit warnings, and `9807d115` emits radius prediction warnings. `68dd7a85` tracks `evaluate_end_to_end.mojo` and `parity_end_to_end.py` and wires them into `tools/check.py`. | Parallel `n_jobs` remains outside this assignment, and the historical comparison supplies no behavior change. Optional-array radius query ergonomics are independent of the landed top-k overload. |

## Implementation PR #151 and interrupted worktree

[PR #151](https://github.com/idlab-discover/moxie/pull/151) was already **merged**
at `12bd15bc`. The GitHub title/body describe LOF warnings, but
`gh pr diff 151` shows tophat sampling at head `0430130c`. The merge has the
same tree as its first parent. A direct Git comparison between that PR head and
current `origin/main` is empty for all three PR paths:

- `algorithms/density/src/moxie/neighbors/_kde_sampling.mojo` uses Numax
  exp/log for the radius root with a one-dimensional fast path.
- `docs/kde-sampling.md` records the derivation and tolerance.
- `tests/parity_kde_sampling.py` checks the same 216 fixtures at the tighter
  tolerance, with exactly matching RNG continuation.

Those contents landed in `eb5ecbb0` via PR #217. The LOF change described
in #151's body landed separately in `7c4e2adc`, with executable cases in
`tests/test_lof.mojo` and `tests/parity_lof.py`. Both slices were rerun below.
No unique code or tests need salvage, and no administrative mutation was made.
The read-only `../moxie-ticket-10` inspection found a clean tracked/untracked
status at `5a4be99b`, already reachable from main, with no neighbors-only
commits or changes to recover. Delivery reports include out-of-family
numerical cleanup already present in Git history.

## Evidence for this review

Live family assembly with the existing locked Mojo 1.0.0 / MAX 26.5.0
environment and local `builds/deps`. Scoped binaries use
`mojo build -O3 --fp-mode=contract=off -I builds/deps -I examples`
from `families/neighbors`, with the named test as input and output in
`builds/`. Oracle scripts use the existing
`../moxie/builds/neighbors/oracle-env/bin/python` and its sibling
`oracle-deps` on PYTHONPATH, with OMP and OpenBLAS threads set to one.

- Rerun: `test_kde_sampling.mojo` through `parity_kde_sampling.py`. All 216
  cases passed using the pinned `sample` body with NumPy/SciPy. Maximum
  absolute error was 7.11e-15, with exact RNG continuation.
- Rerun: `test_lof.mojo` through `parity_lof.py`. Both dtypes passed,
  including training factors, novelty inference, percentile contamination,
  fitted state and exact warning comparisons with the pinned LOF.
- Historical: the October reference report and November delivery records locate
  the broader tree, optimizer, label, consumer and gallery evidence. Gallery
  notebooks historically used a sklearn 1.9.1 wheel. These records and the
  presence of test files do not establish new results. No whole-suite run or
  performance work was done.
