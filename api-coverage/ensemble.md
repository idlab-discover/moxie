# Ensemble API coverage

Source audit of `cac38a17` and the closure changes below, against local
scikit-learn `4358542a1bd39af2e7e1cbace8b9fed067473c5b`. The reference
namespace, `sklearn/ensemble/__init__.py`, exports 19 names. Moxie now
implements all 18 estimators over supported dense inputs and exposes a native
`BaseEnsemble`. The original tracker and October verification predate the dense
boosting, composition, bagging, and anomaly detection implementations.

## Public API

Paths in this table are relative to [source](../src/moxie/ensemble) and
[tests](../families/ensemble/tests). Oracle scripts are paired with the
same-stem `*_driver.mojo` where present. Every concrete estimator exposes
typed configuration through `get_params` and `set_params`.

| sklearn public API | Moxie coverage | Current source and evidence | Remaining gap and follow-up |
| --- | --- | --- | --- |
| `BaseEnsemble` | Adapted. Typed estimator configuration, fitted member storage, length and indexing. | `_forest_engine.mojo`; `test_forest_engine.mojo`, `test_contracts.mojo`. [Engine contract](../families/ensemble/docs/forest_engine.md) | Python string-driven `estimator_params` forwarding and direct iteration have no equivalent on the base. Iterate the member list and configure its typed prototype. |
| `RandomForestClassifier` | Dense subset. Weighted fit/accuracy, prediction, probabilities/log probabilities, leaf IDs, OOB, warm start, class weights and member inspection. | `_forest.mojo`, `_forest_engine.mojo`; `test_public_forests.mojo`, `test_typed_labels.mojo`, `test_composition.mojo`, `public_forest_parity.py`, `public_edge_parity.py`. | Forest gaps below. |
| `RandomForestRegressor` | Dense subset. Weighted fit/R², prediction, leaf IDs, OOB, warm start and member inspection. | Same forest source and public tests. | Forest gaps below. |
| `ExtraTreesClassifier` | Dense subset. Forest classifier methods and attributes with randomized splits and bootstrap off by default. | Same forest source and public tests. | Forest gaps below. |
| `ExtraTreesRegressor` | Dense subset. Forest regressor methods and attributes with randomized splits and bootstrap off by default. | Same forest source and public tests. | Forest gaps below. |
| `HistGradientBoostingClassifier` | Dense subset. Binary/multiclass log loss, weights and class weights, numeric and categorical input, constraints, early stopping, warm start, margins, probabilities and staged responses. | `_hist_gradient_boosting/classifier.mojo` and its sibling engine modules; `test_hgb_classifier.mojo`, `hgb_classifier_parity.py`, `test_hgb_named.mojo`, `hgb_named_parity.py`. [Contract](../families/ensemble/docs/hgb-classifier.md) | Native scorer-name dispatch covers the documented metrics. Python callable scorers and mutable constructor RNG need typed callbacks and a fit-scoped RNG contract. |
| `HistGradientBoostingRegressor` | Dense subset. Squared, absolute, gamma, Poisson and quantile losses, named/categorical input, weights, constraints, early stopping, warm start, R² and staged prediction. | `_hist_gradient_boosting/regressor.mojo`; `test_hgb_regressor.mojo`, `hgb_regressor_parity.py`, `test_hgb_named.mojo`, `hgb_named_parity.py`. [Contract](../families/ensemble/docs/hgb-regressor.md) | Same scorer/RNG exclusions as the classifier. The named regression scorers use native dispatch. Custom metrics such as parameterized pinball scoring need a typed callback and history parity fixture. Named metadata follows the native table contract. |
| `GradientBoostingClassifier` | Dense subset. Binary/multiclass log loss and binary exponential, margins, probabilities, staged responses, apply, importances, weights, OOB histories, custom init, typed monitor, borrowed RNG and named numeric tables. | `_gb_classifier.mojo`, `_gb.mojo`; `test_gb_classifier.mojo`, `gb_classifier_parity.py`, `test_gb_named.mojo`, `gb_named_parity.py`. [Contract](../families/ensemble/docs/gradient-boosting-classifier.md) | Python monitor locals and constructor RNG identity are represented by a typed stage snapshot and fit-scoped borrowing. Sparse paths need shared storage. |
| `GradientBoostingRegressor` | Dense subset. Squared, absolute, Huber and quantile losses, weighted R², staged predictions, apply and importances, OOB histories, custom init, typed monitor, borrowed RNG and named numeric tables. | `_gb.mojo`; `test_gb_regressor.mojo`, `gb_regressor_parity.py`, named tests above. [Contract](../families/ensemble/docs/gradient-boosting-regressor.md) | Same monitor, RNG and sparse limitations. Pathological nonfinite stage gradients raise and preserve fitted state; reference behavior is not established for that failure path. |
| `VotingClassifier` | Dense subset. Hard/soft and weighted voting, sample weights for capable members, dropped slots, label encoding, predictions, accuracy, probabilities and flattened/per-member transform. | `_voting.mojo`; `test_voting_classifier.mojo`, `voting_classifier_parity.py`. [Contract](../families/ensemble/docs/voting-classifier.md) | Static heterogeneous tuple, single-output classification and fixed dense transform types. Named inputs and configurable output need table/output overloads. |
| `VotingRegressor` | Dense subset. Weighted predictions/R², transforms, dropped slots, explicit weight forwarding and fitted member snapshots. | `_voting.mojo`; `test_voting_regressor.mojo`, `voting_regressor_parity.py`. [Contract](../families/ensemble/docs/voting-regressor.md) | Static heterogeneous tuple and single target. Named input and configurable transforms need table/output overloads and contracts. |
| `StackingClassifier` | Dense subset. Out-of-fold responses, typed final classifier, auto/explicit response selection, prefit, passthrough, drops, weighted fit, transforms, probability and decision methods. | `_stacking_classifier.mojo`, `_stacking.mojo`; `test_stacking_classifier.mojo`, `stacking_classifier_parity.py`. [Contract](../families/ensemble/docs/stacking-classifier.md) | Single target and typed response capabilities. Multilabel stacking needs multilabel targets, per-output alignment and a compatible final estimator. CV uses typed split settings/cursors. Named inputs, configurable output and general routing need native overloads. |
| `StackingRegressor` | Dense subset. Out-of-fold predictions, default RidgeCV/custom final estimator, prefit, passthrough, drops, weighted fit, transforms and R². | `_stacking.mojo`; `test_stacking_regressor.mojo`, `stacking_regressor_parity.py`. [Contract](../families/ensemble/docs/stacking-regressor.md) | Typed CV and single regression target. Array output is fixed; named table inputs and output selection need native overloads. |
| `AdaBoostClassifier` | Dense SAMME. Weighted fit, typed weak learner, staged prediction/margins/probabilities/scores, named numeric input and importances for capable learners. | `_adaboost_classifier.mojo`; `test_adaboost_classifier.mojo`, `adaboost_classifier_parity.py`. [Contract](../families/ensemble/docs/adaboost-classifier.md) | Learners must provide weight support. Mutable RNG is passed per fit. Arbitrary Python estimator attributes and routing require a native capability contract. |
| `AdaBoostRegressor` | Dense AdaBoost.R2. Three losses, weighted resampling, median prediction/R², staged responses, named numeric input and importances for capable learners. | `_adaboost_regressor.mojo`; `test_adaboost_regressor.mojo`, `adaboost_regressor_parity.py`. [Contract](../families/ensemble/docs/adaboost-regressor.md) | Mutable RNG is passed per fit. Keep further custom-member parity scoped to the typed learner capabilities. |
| `BaggingClassifier` | Dense subset. Row/feature draws, weighted sampling, probability averaging or hard voting, member-capability margins, OOB, warm start, sample/feature inspection and named inputs. | `_bagging_classifier.mojo`, `_bagging.mojo`; `test_bagging_classifier.mojo`, `bagging_classifier_parity.py`. [Contract](../families/ensemble/docs/bagging-classifier.md) | Single target and typed member responses/weight forwarding. Arbitrary method metadata needs native routing support. |
| `BaggingRegressor` | Dense subset. Row/feature draws, weighted sampling, OOB, warm start, multioutput and named inputs, member and draw inspection. | `_bagging.mojo`; `test_bagging_regressor.mojo`, `bagging_regressor_parity.py`. [Contract](../families/ensemble/docs/bagging-regressor.md) | Member type fixed at compile time. OOB is single-output because the native accumulator is a vector. The pinned reference multioutput OOB fixture also raises, during broadcasting. Arbitrary Python fit and inference kwargs need a native routing contract. |
| `IsolationForest` | Dense subset. Fit and fit-predict, scores/margins, ±1 labels, contamination offset, weighted sampling, named inputs and warm start. | `_iforest.mojo`; `test_isolation_forest.mojo`, `isolation_forest_parity.py`. [Contract](../families/ensemble/docs/isolation-forest.md) | The native tree encoder rejects infinity, which the pinned isolation estimator accepts. Any extension needs an isolation-specific tree input contract and tests for infinite values during fit and score. Sparse input and Python routing need shared contracts. |
| `RandomTreesEmbedding` | Dense subset. Weighted fit and fit-transform, transform, leaf IDs, learned output names, named numeric input, native table output and inspection. Integer seeds and borrowed RNG support warm starts. | `_api.mojo`, `_api_types.mojo`, `_forest_engine.mojo`; `test_random_trees_embedding.mojo`, `random_trees_embedding_parity.py`. [Contract](../families/ensemble/docs/random-trees-embedding.md) | The constructor keeps `sparse_output=True`; fitting requires an explicit `False`. Shared sparse storage is needed for sparse input, output and decision paths. Table output uses native container methods on matrix inputs. |

### Forests and common differences

- [Forest contract](../families/ensemble/docs/forests.md) describes the compile-time
  Float32/Float64 feature selection and Float32 tree preparation, typed numeric
  and string class labels, compile-time multioutput and per-output probability
  lists. Member and sample inspection use methods. Iterate `estimators_()`
  and expect Int64 sampled indices, compared by value with sklearn's Int32
  indices. The typed parameter record preserves the distinction between
  configuration and fitted state. Learned fields are empty or sentinel-valued
  before fit, while inference and the feature-importance capability check fitted state.
- Forest `decision_path` requires CSR and node offsets. The
  `compile_fail/dense_path.mojo` probe documents the dense capability boundary.
  Sparse inputs/outputs across the family follow the maintainer's sparse deferral.
- Forest fits accept nonnegative `verbose` and print member progress for
  `verbose > 1`. The serial implementation emits member lines. Joblib's
  scheduler diagnostics have no native equivalent. `fit_with_random_state`
  advances a caller-owned mutable stream and leaves constructor seed/None
  configuration intact. Callable OOB scores still require a typed callback.
  The pinned reference supplies encoded targets and argmax class indices
  for classification, and targets and OOB predictions for regression.
  Named forest inputs and `feature_names_in_` need the shared `ColumnTable`
  alignment contract integrated at the public entry points.
- Forest fit validates `n_jobs=0`. After a parameter update to zero, native
  inference still runs. Pinned `predict` and `apply` raise `ValueError` on
  valid inference inputs. Share the inference guard and test post-fit
  parameter updates to close that gap.
- `get_feature_importances` now exposes forests through the dense
  `FeatureImportancesProvider` capability (`4cb50a38`, `test_public_forests.mojo`).
  The feature-selection owner's `tests/feature_selection/parity_forest_importance.py`
  covers dense `SelectFromModel(ExtraTreesRegressor)` and additional forest
  selector combinations. Those cross-family tests were not rerun here.
- Native fit is fluent and clone is configuration-only. Typed lists, tuples,
  parameter records, options and string variants replace Python runtime
  dispatch. Warnings use stderr or native warning records. The family has no
  blanket Python metadata-routing equivalence. Typed sample-weight capability
  is checked through each supported composition path. Ensemble `n_jobs`
  accepts supported nonzero values with serial execution. Parallel scheduling
  is outside this assignment.
- Pinned parity is fixture-based. A known tree-owner impurity accumulation
  difference affects the last digits of forest importances
  ([engine notes](../families/ensemble/docs/forest_engine.md)). Public oracle
  checks use exact discrete comparisons and component-specific floating-point
  tolerances for arithmetic and solver differences.

The native extension surface is listed in
[EXPORTS.json](../families/ensemble/EXPORTS.json). `_base.mojo` defines
`EnsembleClassifier`, `EnsembleRegressor`, `ProbabilisticEnsemble`,
`DecisionEnsemble`, `StagedPredictor`, `IsolationDetector` and the legacy
`ForestInspection` trait. Concrete dense consumers use
`DenseForestInspection` in `_engine_api.mojo`. The legacy path signature
provides no CSR implementation. `test_capabilities.mojo`,
`test_contracts.mojo` and the compile-fail probes are interface evidence.
The typed parameter records, `StackingCV`, histogram categorical selector
and gradient monitor/stage types are covered by their estimator-specific
contracts.

## Original tracker disposition

| Part | Disposition and remaining work |
| --- | --- |
| 1. Histogram boosting | Dense classifier and regressor shipped with an independent binned-tree engine. Deliveries 001–015 and 017–030 cover binning, histogram/subtraction, splits, grower, raw predictor, losses, feature subsampling, fitting, warm start, categorical/named inputs and scorer groups. `hgb_{binning,histograms,splitting,grower,losses,classification,classifier,regressor,named}_parity.py` anchors the individual checks. Delivery 031 added `plot_hgbt_regression.ipynb` (synthetic electricity data) and `plot_monotonic_constraints.ipynb` (native prediction grids). Open scorer/RNG and input-subset items are in the API table. |
| 2. CART gradient boosting | Dense estimators, typed monitors, named inputs, borrowed RNG and custom initializers shipped in 032–035 and 037–039. `gb_{classifier,regressor,named}_parity.py` covers the chosen paths. 040 added the executed `plot_gradient_boosting_regression.ipynb`. Sparse and Python callback-object semantics remain outside the dense contract. |
| 3. Forest Float64 input | Resolved in `d2437d18` (016). All four constructors select `feature_dtype=DType.float64`. `test_composition.mojo` and `public_forest_parity.py` cover Float64 scaler and imputer pipelines. |
| 4. Voting and stacking | Dense typed tuples and native CV response alignment shipped in 042–045. Voting/stacking parity is estimator-specific. 048–050 added voting/stacking regression and voting classification notebooks plus nested regression CV. Dense multilabel stacking and the gallery’s LassoCV blend remain open. The notebook checks RidgeCV and the positive linear blend. Native LassoCV now exists. Add it as a typed final regressor and validate the gallery variant. |
| 5. AdaBoost | Dense SAMME and AdaBoost.R2 shipped in 046–047, with named classifier input in 051. The Iris forest notebook includes AdaBoost, 052 added the three AdaBoost gallery notebooks, and 053 updated `notebooks/pipeline/plot_classifier_comparison.ipynb`. Compare through the two AdaBoost contract/oracle pairs. |
| 6. Bagging | Dense generic members, feature-first draws, weighted sampling, OOB and warm-start replay shipped in 054–055. Both dedicated parity suites exist. The bias–variance gallery is still missing; port its synthetic dataset and share seeded samples across the tree and bagging fits. See the API table for member capabilities and routing. |
| 7. IsolationForest | Dense scoring, offsets, prediction, RNG and named features shipped in 056. `test_isolation_forest.mojo` and `isolation_forest_parity.py` cover public behavior. No ensemble notebook covers the anomaly galleries. Port the synthetic isolation example with seeded predictions and offset checks before claiming gallery coverage. |
| 8. RandomTreesEmbedding | Recovered the interrupted 057 dense implementation, engine progress, usage and contract/oracle tests. The retained module/export paths keep the shared assembly manifest compatible. Added validation before converting invalid strided inference inputs. Dense one-hot output has fresh pinned parity below. Sparse output remains a separate deferral. |
| 9. Forest leftovers | Dense feature-importance adapter shipped. Iteration via the member list is documented. This closure adds progress and a fit-scoped borrowed RNG. Callable OOB and named features still need the native contracts above. Sparse paths and concurrent building are outside the scoped closure. |
| 10. Adaptations | The reference surface is mapped above. Float64 features are now selectable. Static typing, native snapshots, pre-fit sentinel fields, errors, warnings and typed configuration remain portable usage differences. |

Delivery numbers refer to `15-NNN/result.json`. Every commit named by a
nonempty delivery report was confirmed as an ancestor of the audited HEAD.
The absent report numbers 036 and 041 carry no additional delivery claim.
Gallery paths above are under `notebooks/ensemble/` unless fully qualified.

## Validation and PR disposition

The initial audit checked the pinned namespace, current source, scoped test
entry points, local commit ancestry and interrupted staged diff. October parity
and notebook counts and the November delivery runs are historical. The closure
reran only the changed estimator paths. It reused the existing source-built
oracle read-only after verifying its recorded revision and local archive hash.
The current assembly and binaries were built in this checkout with locked
Mojo 1.0.0.

| Fresh check | Result |
| --- | --- |
| `test_random_trees_embedding.mojo` and `random_trees_embedding_parity.py` | Six native contracts and 12 pinned fixtures passed. Leaves, output shapes, indicators, names, member seeds and sampled indices matched exactly. Feature importances matched within the fixture's `1e-14` absolute tolerance, with zero observed difference. |
| `test_public_forests.mojo` and `public_forest_parity.py` | Public contracts passed. The oracle passed 42 configurations and 50 fits, including both Float64 pipelines. Labels, shapes, predictions, probabilities, leaves and bootstrap rows matched exactly. |
| `public_edge_driver.mojo` and `public_edge_parity.py` | 29 cases matched exactly or raised the same error class. New cases cover warm-start member progress lines, negative verbosity, weighted borrowed RNG seeds and stream advancement, and a normal refit using the original configured seed. The two documented pre-fit differences are empty importances and the `NotFittedError` for `estimators_samples_()`. |

`families/ensemble/tools/check.py` exposes targeted contracts/oracles, including
`random-trees-embedding`, `public-forests`, `hgb-classifier`, `hgb-regressor`, `hgb-named`,
`gb-classifier`, `gb-regressor`, `gb-named`, and the estimator-named voting,
stacking, AdaBoost, bagging and isolation subcommands. The broad parity loop
does not invoke every targeted estimator oracle.

No open implementation PRs were supplied for administrative closure. Delivery
057 had an empty result file and a staged diff in the read-only interrupted
checkout. Its six historical native passes lacked a completed report. This
closure integrates its unique dense changes. The implementation and parameter
record occupy the existing `_api` and `_api_types` module slots, with the
record available through `RandomTreesEmbedding.Params`. The proposed shared
manifest rewrite and new top-level parameter-record export were unnecessary
for that integration.
