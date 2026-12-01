# Tree API coverage and tracker #14 disposition

Source reviewed at Moxie `cac38a1787b00c7c1d5754ea42ebff7a3cd16b24`.
The clean local scikit-learn checkout is `4358542a1bd39af2e7e1cbace8b9fed067473c5b`
(1.10.dev0). The reference inventory is `sklearn/tree/__init__.py` (`__all__`),
`sklearn/tree/_classes.py`, `_tree.pyx`, `_export.py`, and
`sklearn/tree/tests/test_tree.py` / `test_export.py`. The current assembly
manifest owns the dense tree implementation under `src/moxie/tree`. The
October reference map and November delivery reports are historical evidence.

All eight reference exports have native counterparts. Close the tracking PR
with the dense work accounted for below. The sparse backlog, explicit native
API differences, and follow-ups keep this a partial drop-in port.

## Public module surface

Paths in the table are relative to the repository root. Tests listed here
are current coverage locations. See the validation section for rerun status.

| scikit-learn export | Current status and behavior | Implementation and evidence |
| --- | --- | --- |
| `BaseDecisionTree` | Adapted. Generic native implementation specialized at compile time by classifier/regressor, extra tree, label representation and feature dtype. Python ABC inheritance and dynamic dispatch have no native equivalent. | `src/moxie/tree/_classes.mojo`, `_dense_api.mojo` in the same directory. `tests/tree/test_capabilities.mojo`, `test_contracts.mojo` and `compile_fail/` in the same test directory. |
| `DecisionTreeClassifier` | Dense implementation. Defaults Gini and best splitter. Entropy/log loss, sample/class weights, categorical selection, monotonic constraints and multioutput within the restrictions below. | `src/moxie/tree/_classes.mojo`. `tests/tree/test_estimators.mojo`, `parity.py`, `labels_parity.py`, `categorical_parity.py` and `weight_edges_parity.py`. |
| `DecisionTreeRegressor` | Dense implementation. Defaults squared error and best splitter. Also Poisson and absolute error; numeric NaNs supported. Categorical absolute error raises as in sklearn. MAE with nonpositive total weight raises because the pinned median search is undefined there. | `src/moxie/tree/_classes.mojo`, `_criterion.mojo`. `tests/tree/parity.py`, `test_mae.mojo`, `mae_parity.py` and `weight_edges_parity.py`. |
| `ExtraTreeClassifier` | Dense implementation. Defaults Gini, random splitter and `max_features="sqrt"`. Same native target and probability contract as DecisionTreeClassifier. | `src/moxie/tree/_extra_classes.mojo`, `_classes.mojo`. `tests/tree/test_extra.mojo`, `parity.py`, `categorical_parity.py`, `labels_parity.py`. |
| `ExtraTreeRegressor` | Dense implementation. Defaults squared error, random splitter and `max_features=1.0`. Shares regression criteria, including MAE with NaN, and the typed feature contract. | `src/moxie/tree/_extra_classes.mojo`, `_classes.mojo`. `tests/tree/test_extra.mojo`, `parity.py`, `mae_parity.py`, `float64_parity.py`. |
| `export_text` | Implemented numeric report and categorical extension. Categorical reports show fitted sets and missing/unknown routing because the pinned Python routine prints a numeric rule for such nodes. Custom class names for multioutput classification raise because the report's single list cannot identify class domains per output. | `src/moxie/tree/_export.mojo`. `tests/tree/test_export_text.mojo`, `export_text_parity.py`, `mixed_parity.py`. |
| `export_graphviz` | Adapted DOT string. Caller writes files. Boolean `class_names=True`, Python file objects and Python color specifications are absent from this typed interface. Names are typed lists, colors use `#RRGGBB`, decimals use native fixed notation, and categorical labels identify fitted sets. | `src/moxie/tree/_export.mojo`. `tests/tree/test_export_graphviz.mojo`, `export_graphviz_parity.py`. |
| `plot_tree` | Adapted standalone SVG with native layout and optional font size. Python axes, Matplotlib artists and their layout require a graphics binding. Shared labels, colors and categorical annotations follow the DOT contract above. | `src/moxie/tree/_export.mojo`. `tests/tree/test_plot_tree.mojo`, `export_graphviz_parity.py`. |
| `export_treelite` (Moxie extension) | Present in source, blocked in the locked build. The live Balsa dependency uses Mojo 1.2 syntax in `balsa/wire.mojo`. Categorical trees and one-class classifier outputs are excluded by the converter; its missing branch follows Treelite's convention and can differ from sklearn. | `src/moxie/tree/_export.mojo`, `tests/tree/test_export.mojo`, `parity_driver.mojo`, `parity.py` (default mode). See the [owner request](../COMMON-FAMILY-REQUIREMENTS.md). |

## Estimator methods and fitted state

Unless indicated, methods below are implemented in
`src/moxie/tree/_classes.mojo`. Test files named without a prefix here live in
`tests/tree/`.

| API | Status, native contract and evidence |
| --- | --- |
| Constructor, `get_params`, `set_params`, clone | Typed `TreeParams` snapshot and replacement, and an unfitted configuration clone. Record field updates replace Python keyword mappings. `SampleCount` / `FeatureCount` variants distinguish counts, fractions and string selectors. `max_depth`, `max_leaf_nodes`, and seeded `random_state` use `Optional[Int]`. Alias `friedman_mse` normalizes only during regressor construction. An explicit empty criterion is currently treated as the default. sklearn rejects it at fit. See `test_tree_edges.mojo`, `test_composition.mojo`. |
| `fit` | Validates and publishes replacement state after success. Fluent mutable borrow. Weighted and table overloads. Default input is rank-two Float32; a Float64 specialization narrows numerical columns to Float32 and retains original categorical identities. Pure Mojo has no ndarray coercion from arbitrary Python containers. Generic traits use a fixed matrix dtype; `TreeTable` overloads accept Float32 numeric and shared string categorical columns. See `test_estimators.mojo`, `test_tree_edges.mojo`, `float64_parity.py`, `mixed_parity.py`. |
| `predict` | Typed vector for one output, matrix/typed string target for several. Float64 regression or the classifier's Float64/Float32/Int64/string label domain. Mixed objects, other label dtypes and non-integral numeric classes are outside the current label contract. See `parity.py`, `labels_parity.py`, `test_labels.mojo`. |
| `predict_proba`, `predict_log_proba` | Classifier-only, always a list of Float64 matrices in fitted class order. Fixed result type also for one output. See `parity.py`, `test_estimators.mojo`, `compile_fail/regressor_probability.mojo`. |
| `score` | Accuracy including multilabel subset accuracy, or uniform-average R²; accepts optional weights. sklearn also declines multiclass-multioutput accuracy. See `test_tree_edges.mojo`, `parity.py`, `weight_edges_parity.py`. |
| `apply` | Int64 vector of fitted leaf IDs. Public `check_input` argument is retained as a compatibility parameter and still validates/encodes; fit, predict and predict_proba omit the flag. Already encoded Float32 data can use the separate encoded entry points with a shape check. See `parity.py`, `test_prepared.mojo`. |
| `decision_path` | Unsupported for both dense and sparse input because the reference result is a CSR node indicator. Explicit absence tested by `compile_fail/dense_path.mojo`. |
| `get_depth`, `get_n_leaves` | Implemented with pre-fit guards. See `test_records.mojo`, `structure_driver.mojo` and `parity.py`. |
| `cost_complexity_pruning_path` | Returns `PruningPath` with Float64 alpha/impurity vectors instead of a Python Bunch. Uses an unpruned configuration clone. See `src/moxie/tree/_builders.mojo`, `parity.py`, `test_estimators.mojo`. |
| `classes_`, `n_classes_` | Always lists by output to preserve static types. Domains are sorted and typed. Regressors share the native record layout and do not supply classifier capabilities. See `test_labels.mojo`, `labels_parity.py`. |
| `n_features_in_`, `feature_names_in_`, `n_outputs_`, `max_features_`, `is_categorical_` | Implemented with optional owned feature-name and Boolean-mask lists. Name checking and selector order follow the native `TreeTable` schema. Named-to-unnamed transitions are positional and omit the Python warning. See `test_metadata.mojo`, `test_mixed_tables.mojo`, `float64_parity.py`. |
| `feature_importances_` | Normalized Float64 vector. Shared `get_feature_importances()` checks fitted state and returns an owned snapshot in feature order. See `feature_importance_selection_driver.mojo`, `feature_importance_selection_parity.py`. |
| `tree_` | `TreeData` in `src/moxie/tree/_records.mojo`. Owns nodes and Float64 values, with eight owned parallel array snapshots and `n_leaves()`. Leaf child/feature/threshold sentinels are -1/-2/-2.0. Native `Node.split_kind` is -1 on leaves; sklearn can retain an unused split kind. `Tree.compute_node_depths(tree_)` and other storage operations are in `src/moxie/tree/_tree.mojo`; `TreeData` lacks sklearn's directly callable depth method. See `test_records.mojo`, `structure_driver.mojo`, `parity.py`, `storage/parity.py`. |
| `get_metadata_routing`, `set_fit_request`, `set_score_request`, `__sklearn_tags__` | Unsupported at the concrete tree API. Native weighted fit/score are callable explicitly; tree has no metadata request provider. Python dynamic tags have no matching runtime interface. Follow up by exposing the covered sample-weight requests through `src/moxie/metadata_routing.mojo`'s existing contracts, with composition and clone tests. |
| Python warnings, pickle/repr | No Python warning emission or Python object serialization. Tree has no native `ModelSchema`; Balsa export is a separate interchange extension. Follow up with versioned tree snapshots and corrupt-state checks if native persistence is needed. |

`fit_with_random_state` borrows a mutable native RNG context. Passing integer
`random_state` starts a seeded stream at each fit, while `None` uses entropy
instead of NumPy's global singleton. `TreeParams`, `TreeTable`, `TreeColumn`,
`StringColumn`, `PreparedTreeInput`, `TreeInputEncoder`, and
`prepare_fit` / `fit_prepared` / `*_encoded` are native interfaces.
The prepared-input contract preserves a reusable fit encoding and separates
bootstrap weights from class weights. See `tests/tree/test_prepared.mojo`,
`forest_member_parity.py` and the [estimator guide](../docs/tree/estimators.md).
Legacy `TreeInspection` and classifier/regressor API traits require a path
result. Concrete trees implement the dense inspection traits.

## Tracker #14 parts

| Part | Disposition and current evidence |
| --- | --- |
| 1. Path and sparse input | Maintainer deferral remains. No CSR/CSC traversal or CSR-producing tree path has been implemented. Resume under the separate local sparsity backlog (`../moxie-sparsity/sources/pr-14.md`, cross-reference #1 part 4) once a shared sparse storage contract is approved. Keep the compile-fail probe. |
| 2. Parallel node arrays | Implemented by `9e80f9a1`. Eight typed snapshot methods, reference sentinels and leaf count are in `_records.mojo`; `tests/tree/test_records.mojo` checks ownership and `structure_driver.mojo` with `parity.py --structure-only` checks exact arrays. The updated `notebooks/tree/plot_unveil_tree_structure.ipynb` uses the accessors. |
| 3. MAE with NaN features | Implemented by `0742bec9`. The dense encoder accepts NaNs and the existing weighted criterion operates on the chosen missing partition (`_classes.mojo`, `_criterion.mojo`, `_splitter.mojo`). `tests/tree/test_mae.mojo`, `mae_driver.mojo`, `mae_parity.py` and `forest_member_parity.py` cover both splitters, sample weights and both missing routes. |
| 4. Monotonic constraints with NaNs | Implemented by `afbfab5a`. Splitter/builder bounds consume the selected missing partition (`_splitter.mojo`, `_builders.mojo`). `tests/tree/monotonic_missing_driver.mojo` and `parity.py` cover both splitters and builders, regression and binary classification. Forest-member oracle covers shared prepared input. Multiclass/multioutput monotonic fits and nonzero signs on categorical columns remain excluded by the reference contract. |
| 5a. Float64 features / pipeline | Implemented by `a5aa5e97` with a compile-time dtype, preserving Float32 computation and default type. `tests/tree/float64_driver.mojo` / `float64_parity.py` cover strides, category identity and conversion overflow; `test_composition.mojo` checks the default scaler with a Float64 tree. |
| 5b. Bare trees in multiclass | Integrated at the multiclass owner by `9b9eb910`. `src/moxie/multiclass.mojo` bridges the per-output lists and typed targets. `tests/multiclass/test_tree_component.mojo` and `production_parity.py --group tree` are the direct component evidence. See #12 part 1 for the broader owner contract. |
| 5c. Nested tree search | Integrated through `e555c267`, `e65646bf` and `2c8aa19a`. `tests/tree/test_composition.mojo` / `composition_parity.py` test a refitting Float64 search as a pipeline component and under outer CV. `test_multiclass_search.mojo` / `multiclass_search_parity.py` test independent refitting Int64-label searches inside OvR, OvO and output-code wrappers. Typed adapters and parameter callbacks remain necessary; this does not establish arbitrary meta-estimator composition under #3 part 2. |
| 5d. Feature importance selection | Tree provider integrated by `4a7a33af`, generic selection by `32b03fad`. The feature-selection owner preserves native precision for generic and dedicated adapters and recursive ranking (`7b0d8f65`, `a659f1e6`, `0d7bb570`), and preserves Float64 categories in the dedicated adapter (`9b0c9664`). `tests/tree/feature_importance_selection_parity.py` covers the generic tree and forest cases, with Float32 near-tie cases. See [feature selection coverage](feature_selection.md) for owner-specific limits under #5 part 1. |
| 6. Native adaptations and exclusions | Retain typed params, per-output class/probability lists, native RNG, validated public input, typed pruning path and native graphics. See the method and export tables. Revisit Python interoperability only with a defined binding contract. |

## Worktree and implementation PRs

The interrupted `../moxie-ticket-14` checkout was inspected read-only. Its
index and worktree were clean at `446f81b5`. The tree sources, tests, docs and
notebooks had no diff against the audited tree baseline. The last delivery
report (`14-018`) names the integrated commits and describes a successful scoped
run at that older HEAD. There were no open implementation PRs in the supplied
list, no pending PR diffs to reconcile, and no unique interrupted tree patch to
salvage.

## Validation and follow-ups

- The local oracle checkout matches the pin. The fresh assembly receipt and
  source byte checks pass against the current tree modules. Scoped native and
  oracle results are recorded below when completed.
- The October run reported broad native, dense, categorical, mixed-table,
  label, exporter, storage, criteria and notebook coverage. The November
  `14-018` report records 20,699 dense estimator checks, 7,091 MAE, 5,044
  monotonic-NaN, 76,648 exact forest-member, 1,008 Float64, 250 nested pipeline
  and 595 multiclass search comparisons. These reports give historical
  coverage only. The notebooks and suites outside the rerun set were not
  independently verified during this closure.
- The Balsa-dependent build and checkpoint parity need owner alignment under
  [common family requirements](../COMMON-FAMILY-REQUIREMENTS.md). After that,
  build `tests/tree/test_export.mojo` and `parity_driver.mojo` and rerun the
  default `tests/tree/parity.py` checkpoint path. The current codec-independent
  `--estimator-only` path was added by `58033433`.
- Expose the existing node-depth computation through `TreeData` for direct
  ports of the inspection example. Verify root depth=1, stumps, best-first and
  pruned IDs against the pinned oracle. Preserve the storage engine entry point.
- Align invalid empty criteria with sklearn fit-time validation. Check both
  regressors and classifiers, including ExtraTree aliases, and preserve the
  previously fitted tree on failure.
- Larger and adversarial numerical inputs remain outside the bounded oracle
  fixtures. Extend those fixtures only for concrete failures. See
  [dense scope](../docs/tree/scope.md) for input limits and parity tolerances.
