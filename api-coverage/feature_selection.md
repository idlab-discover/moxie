# Feature selection API coverage

Reviewed against Moxie main `19b19e5c0681ea9804ca6eb6d75ca1c98fd49092`
and the clean local scikit-learn checkout at
`4358542a1bd39af2e7e1cbace8b9fed067473c5b` (1.10.dev0).
The upstream export list is `sklearn/feature_selection/__init__.py`. All 19
exports resolve to dense native implementations. The table describes the
supported surface and its bounds. A listed test is a pointer to coverage.
See [validation](#validation) for the subset rerun for this review and the
[scikit-learn BSD notice](../LICENSES/feature-selection-scikit-learn.txt) for
license provenance.

## Public API

Source filenames below are relative to [src/moxie/feature_selection](../src/moxie/feature_selection).
Test filenames are relative to [tests/feature_selection](../tests/feature_selection).
The shared dense selector contract covers `fit`, `fit_transform`, `transform`,
`inverse_transform`, `get_support(indices=...)`, `get_feature_names_out`,
`n_features_in_`, `feature_names_in_`, configuration and clone. The six
univariate filters also publish `scores_` and optional `pvalues_`.
The common adaptations and follow-ups below apply across the table.

| scikit-learn export | Current dense coverage | Source and test evidence | Remaining gap and follow-up |
| --- | --- | --- | --- |
| `SelectorMixin` | Native support mask/indices, column gather, inverse zero insertion, name selection | `_selector_mixin.mojo`, `_selection.mojo`. `test_selection.mojo`, `univariate/test_shared_selection.mojo`, `univariate/parity_names.py --selection-state` | Native trait requires a `SelectionState` snapshot instead of a Python subclass hook. Sparse gather/scatter awaits the sparse owner. Empty selection returns a zero-width result. The Python transform warning has no native inference diagnostic. |
| `VarianceThreshold` | Population variance with NaN handling and zero-threshold range guard, strict comparison, `variances_`, native table output | `_variance_threshold.mojo`. `test_variance.mojo`, `test_fluent.mojo`, `parity_variance.py`, `parity_variance_output.py` | Extracted variance tests cover the statistic and mask, with separate table fixtures. Add extreme-scale Float32/Float64 cases before claiming broad numerical parity. |
| `SelectKBest` | Default `k=10`, native `"all"`, stable ranking, oversized-count fit warning, including `Int.MAX` | `_univariate_selection.mojo`, `_univariate_policy.mojo`. `univariate/test_selectors.mojo`, `univariate/test_policy.mojo`, `univariate/parity.py`, `univariate/parity_warnings.py` | Near ties can cross the cutoff after rounding. Keep exact mask fixtures with separated cutoffs and add focused near-tie cases for supported scorers. |
| `SelectPercentile` | Default 10, fractional percentiles and percentile-boundary ties | Same source, selectors/policy tests and `univariate/parity.py` | Custom scorer composition is fixture-bounded. Add wrapper-level comparisons for scorer errors and reconfiguration. |
| `SelectFpr` | Default `alpha=0.05`, strict p-value cutoff | Same source, selectors/policy tests and `univariate/parity.py` | Requires p-values from the typed scorer. Scores-only scorers cannot define this test. Add near-boundary p-value fixtures. |
| `SelectFdr` | Default `alpha=0.05`, Benjamini–Hochberg selection | Same source, selectors/policy tests and `univariate/parity.py` | Requires p-values. Add repeated and nearly tied tail probabilities to estimator-level coverage. |
| `SelectFwe` | Default `alpha=0.05`, per-feature Bonferroni cutoff | Same source, selectors/policy tests and `univariate/parity.py` | Requires p-values. Add p-values around the corrected cutoff after refitting with a new width. |
| `GenericUnivariateSelect` | All five policies, default `mode="percentile", param=1e-5`, typed `SelectionParameter`, oversized native K-best counts | Same source, selectors/policy tests, `univariate/parity.py`, `univariate/parity_warnings.py` | P-value modes require paired statistics. Broader mode changes with custom scorers need wrapper-level tests. |
| `chi2` | Nonnegative dense features, numeric/string native label domains and numeric binary indicators, scores and p-values | `_univariate_scores.mojo`, `_univariate_probability.mojo`. `univariate/test_scores.mojo`, `univariate/parity.py`, `parity_labels.py` | Finite nonnegative feature arrays and supported label forms only. The tail sweep is bounded. Extend with extreme-scale counts and additional indicator shapes. |
| `f_classif` | Dense ANOVA grouped by native labels, scores and p-values | Same score/probability source and score/label tests as `chi2` | Label forms are typed and the reference bodies use harness-provided validation. Add end-to-end validation on degenerate classes. |
| `f_oneway` | Lists of same-dtype dense groups replace variadic arguments, scores and p-values | Same score/probability source, `univariate/test_scores.mojo`, `univariate/parity.py` | Mixed group dtypes have no coercion contract. Add unequal-sized near-constant groups to numerical stress coverage. |
| `f_regression` | `center=True`, `force_finite=True`, Float64 scores and p-values | Same score/probability source, `univariate/test_scores.mojo`, `univariate/parity.py` | The tail fixtures do not cover all cancellation/near-perfect correlation boundaries. Add adversarial large-offset regressions. |
| `r_regression` | Signed correlations with `center` and `force_finite` switches | `_univariate_scores.mojo`. `univariate/test_scores.mojo`, `univariate/parity.py` | Ill-conditioned near-constant data are beyond the bounded fixtures. Add large-offset independent-dtype cases. |
| `mutual_info_classif` | Dense discrete, continuous and mixed features, native categorical targets, typed feature mask/RNG, serial and column-parallel evaluation | `_mutual_info.mojo`, `_mutual_info_scorer.mojo`. `test_mutual_info.mojo`, `parity_mutual_info.py`, `parity_labels.py` | Sparse auto-discrete path is deferred. Typed RNG replaces Python `RandomState` objects. Extend duplicate/near-neighbor ties beyond the pinned fixtures. |
| `mutual_info_regression` | Dense continuous targets, typed feature mask/RNG, `n_neighbors`, `copy`, and `n_jobs` | Same MI source, native and parity tests as classification | `copy=False` takes mutable X. Float32 distance boundary behavior is documented in [MI](../docs/feature_selection/mutual-info.md). Add boundary fixtures for strided continuous targets. |
| `SelectFromModel` | Typed coefficient/provider adapters, numeric/mean/median/scaled thresholds, integer/typed policy limits, prefit snapshot, weighted fit, conditional `partial_fit`, `estimator_`, `threshold_`, `max_features_` | `_from_model.mojo`, `_model_importance.mojo`, model-specific `_*_importance.mojo`. `test_from_model.mojo`, `test_from_model_incremental.mojo`, `parity_from_model.py`, `parity_from_model_incremental.py`, `parity_from_model_output.py`, `parity_linear_svc.py` | Compatible adapters route fit weights through direct fit, a supervised Pipeline prefix, or final `TransformerPipeline` fit and dense/labeled/configured training projections. General incremental parity is limited by adapter support (production fixture is IncrementalPCA). |
| `RFE` | Count/fraction selection, fixed count/fraction step, stable rankings, `support_`, `ranking_`, `n_features_`, fitted adapter, fit warnings, conditional prediction/score/class/probability/decision methods | `_rfe.mojo`, `_model_importance.mojo`. `test_rfe.mojo`, `test_rfe_path.mojo`, `parity_rfe.py`, `parity_rfe_path.py`, `parity_linear_svc.py` | Supports direct and routed fit/score weights for capable adapters. A supervised Pipeline can fit a routed RFE terminal before projecting its output. Standalone labeled/configured training methods lack a `metadata=` overload. Add direct overloads with validation of fit aliases and table names. Other keyword metadata would need a typed contract. |
| `RFECV` | Typed default/registered/custom scoring, default or materialized folds, serial/parallel fold paths, exact support/ranking and owned `cv_results_` including per-split scores, masks and rankings. Conditional inference as in RFE | `_rfe.mojo`, `_sequential.mojo`, `_sequential_adapter.mojo`. `test_rfecv.mojo`, `parity_rfecv.py`, `parity_named_scorers.py`, classifier-specific parity scripts | Separate explicit fit and score weights are supported. Group-aware splitter requests and general metadata routing are unwired. Add native groups/request forwarding with pinned grouped-fold cases. Near-tie score changes can alter the selected count. |
| `SequentialFeatureSelector` | Forward/backward greedy count, fraction and auto/tolerance modes, default/registered/custom scoring, default or materialized splits, serial/parallel CV, `support_` and `n_features_to_select_` | `_sequential.mojo`, `_sequential_adapter.mojo`. `test_sequential.mojo`, `parity_sequential.py`, `parity_named_scorers.py` | Adapter-owned targets and explicit fit/score metadata replace arbitrary keywords. Add grouped-CV routing through a typed splitter and larger near-tie or failing-fold fixtures. |

## Native ergonomics and limits

- Numeric feature arrays are Float32/Float64 NuMojo storage with compile-time
  types. Supported classification targets include exact Int64 and string
  domains. The direct scores and typed selector scorers have different target
  signatures. For list-target pipelines instantiate `BuiltinScorer` or
  `MutualInfoScorer` with the final estimator's target type.
- Learned fields use owned accessors. Mutating fits and `set_params` return
  a borrow of the original estimator. The typed params record covers
  configuration, and `clone` starts unfitted. Custom wrappers need explicit
  capabilities and matching associated types. Dynamic nested parameter keys,
  arbitrary callback objects and Python estimator introspection have no
  native equivalent. Add typed adapters for concrete new use cases.
- Univariate scores use `ScoreResult` or an owned array and may widen to
  Float64. A `SupportResult` holds either a Boolean list or increasing integer
  indices. Names use `List[String]`. An explicit empty optional name list
  fails width validation, while a bare empty list is the omitted-name shorthand.
  Native output uses `set_output(transform="table")`, with
  `transform_output` or `fit_transform_output` for the configured result.
  Native tables require unique column names.
  Python pandas/Polars containers and their output configuration need a binding
  and container contract. See [plumbing](../docs/feature_selection/plumbing.md).
- Fit warnings are per-estimator records where supported. Python filters,
  warning emission during transform and a global sklearn config switch have no
  native transport. For a transform warning follow-up, define a caller-owned
  diagnostic channel before changing the inference methods.
- Sparse inputs/outputs, labels and importances are deferred by the maintainer.
  Rank-2 dense storage has no sparse gather/scatter or sparse CV slice contract.
  Revisit under the sparse owner with CSR/CSC dtype, layout and output tests.
- Mojo 1.0 can reject fluent `fit` on certain concrete `RFECV` aliases used
  as helper parameters. Use the trait-generic helper documented in
  [migration](../docs/feature_selection/migration.md). Re-run the alias
  reproducer on a future supported compiler.
- Current sources and `DEPENDENCIES.json` govern ownership. The root manifest
  resolves linear model, model selection and neighbors within Moxie. The family
  README now points to those live owners.

## Tracker #5 disposition

| Part | Disposition and current evidence |
| --- | --- |
| 1. Model coverage and importance extraction | Substantially delivered for dense use. `DenseFeatureImportance` in `_model_importance.mojo` consumes the shared `FeatureImportancesProvider` or a typed coefficient accessor, with specialized adapters for learner-specific behavior. Current exports include Ridge/RidgeCV, linear and coordinate regressors and their CV variants, forest/tree, linear SVC/SVR, linear-kernel SVC/NuSVC/SVR/NuSVR, logistic and ridge classifiers and their CV variants, and IncrementalPCA. See `parity_forest_importance.py`, `parity_linear_svc.py`, `parity_svc.py`, `parity_svr_importance.py`, `parity_ridge_classifier.py`, `parity_logistic_importance.py` and [model adapter guide](../docs/feature_selection/from_model.md). Arbitrary dotted paths and runtime callable dispatch remain outside the typed ABI. New adapters need per-capability tests and pinned estimator parity. |
| 2. Univariate selector + classifier Pipeline | Delivered for documented list target domains in `_univariate_selection.mojo` and `_mutual_info_scorer.mojo`. See `univariate/test_native_labels.mojo`, `test_pipeline.mojo`, `parity_labels.py`, and `notebooks/feature_selection/plot_feature_selection_pipeline.ipynb` (`c3854172`). Mismatched associated target types still fail at compile time. Add a new typed scorer case when adopting another label representation. |
| 3. Missing LogisticRegression and RidgeCV | Delivered for the reported examples. `_logistic_importance.mojo`, `_ridge_cv_importance.mojo`, `test_logistic_importance.mojo`, `test_ridge_cv_importance.mojo`, `parity_logistic_importance.py`. The current RFECV, RFE digits and diabetes notebooks use native models. `bd2382bc` replaced the diabetes Ridge oracle-alpha workaround. Current notebook rerun scope is below. |
| 4. CV/search over selector pipelines | Delivered for the reported dense compositions. Shared `BaseEstimator.Params` supplies `Copyable & Deinitable`. See `notebooks/svm/plot_svm_anova.ipynb` (`0c59b555`), `notebooks/compose/plot_compare_reduction.ipynb` (`1291b6f8`), and the native example in [univariate API](../docs/feature_selection/univariate/api.md). Search uses typed candidates and matching adapters. Generic fit/scoring/group routing remains a cross-family capability question. |
| 5. Selector names in ColumnTransformer | Delivered. Filters, variance and model selectors expose `FeatureNamesOut` through their concrete type or `SelectorMixin`. See `univariate/parity_names.py` and `notebooks/release_highlights/plot_release_highlights_1_1_0.ipynb`. Extend integration fixtures when adding a new selector or a new column container. |
| 6. Scorer names, parallelism and Python facilities | Native registry names such as ROC AUC and negative MSE work with a matching `NamedScorer` in SFS/RFECV (`b71d968e`, `parity_named_scorers.py`). Parallel folds/columns already exist for SFS, RFECV and MI (`_sequential.mojo`, `_rfe.mojo`, `_mutual_info.mojo`). Native tables and fit warning records exist. Typed aliases route supported SelectFromModel and RFE sample weights (`7b32e3d9`, `76c3cb0e`, `parity_linear_svc.py`). Python facilities, arbitrary metadata and unsupported registered responses remain bounded by the native interfaces and adapter capabilities above. |

## Implementation PR disposition

Both PRs were open when first inspected. They now show as merged. The
reconciliation commits have the same trees as their first parents, and
main at `379d2371` has the same family production and test files as the
audited base.

| PR | Diff reviewed against current main | Disposition |
| --- | --- | --- |
| [#153](https://github.com/idlab-discover/moxie/pull/153) | GitHub head `a04e35b1` contains RidgeClassifier changes despite its SVC title and body. Git patch equivalence maps the entire actual head patch to `ed1c3d92`. Current adapter, manifest/consumer registrations, `test_ownership.py`, `test_ridge_classifier_importance.mojo` and `parity_ridge_classifier.py` preserve the contribution. The SVC work named in the body landed separately in `837d4a3b`. See `_svc_importance.mojo`, `test_svc_importance.mojo` and `parity_svc.py`, including later Float32 coefficient precision coverage. | Reconciled by `117c4d84`. The actual patch and the implementation cited in the description are both in main. |
| [#276](https://github.com/idlab-discover/moxie/pull/276) | GitHub head `8e452995` is patch-equivalent to `a52ac3f9`. Its guide and fixture are in `docs/feature_selection/classifier-selection.md` and `notebooks/feature_selection/plot_rfe_with_cross_validation.ipynb`. `2f7191e0` changed the current fixture to two workers while retaining the same comparison outputs and assertions. | Reconciled by `61a4315b`. Main includes the full contribution and the later edit preserves the fixture and checks. |

The read-only ticket worktree was clean. Its tip `76c3cb0e` is an ancestor
of main. Earlier deliveries `23ac2051` and `3d7a7864` are already integrated.
Their reports describe their own runs. The retained record predates the
latest base and does not establish a fresh parity run.

## Validation

- Rerun on the audited baseline with the existing locked Mojo 1.0/MAX 26.5
  environment: root live assembly, live assembly for both isolated consumers,
  and `python tests/feature_selection/test_ownership.py`. These verify exports,
  ownership and live source bytes. The manifest's Snappy package requirement
  was satisfied with an ignored hard link to the locked environment's existing
  binary package. The run reused the existing environment.
- Reran the current multiclass RFECV gallery for PR #276. The notebook
  executed in memory with its oracle lookup pointed at the existing source-built
  installation and receipt. Its 23 comparisons passed, including three retained
  features, names, final ranking, predictions and all five folds' results. The
  tracked notebook was preserved.
- For PR #153, `parity_ridge_classifier.py` passed 2,534 comparisons
  for SelectFromModel, RFE and RFECV across Float32 binary, Float64
  multiclass and Float64 multilabel fixtures. It loads the pinned RidgeClassifier
  and selector bodies. The native RidgeClassifier adapter contract passed in
  both isolated consumer assemblies.
- The SVC work cited in PR #153 passed 2,692 comparisons in
  `parity_svc.py` against the pinned selector bodies and LIBSVM.
  `test_svc_importance.mojo` passed the root Pipeline contracts for both
  SVC and NuSVC. The isolated manifests had omitted the live ν-SVM owner even
  though they exported its importance adapters. They now declare that owner,
  and `test_svc_consumer.mojo` compiled and fitted both SVC and NuSVC selectors
  in each isolated consumer. The ownership check passed on all three assemblies.
- The public `test_univariate.mojo` reproduced the `Int.MAX` error against
  the audited baseline and passed after the policy fix, alongside
  `univariate/test_policy.mojo`. The regression checks the full support mask
  in both dtypes. `univariate/parity_warnings.py` passed 16 exact comparisons
  of warning category, order and text against the pinned selector classes.
- The root `test_from_model.mojo` passed. A rerun of
  `parity_linear_svc.py --select-from-model-only` passed 703 comparisons,
  including the new terminal `TransformerPipeline` weight-alias case.
  The fixture compares dense and native table values, names and weighted
  coefficients, and checks rejection of an unknown metadata key before fitting.
- Historical evidence consists of the October family verification and the
  November delivery reports. The older percentile and p-value fixes are present
  in `_univariate_policy.mojo` and `_univariate_probability.mojo`. Earlier
  parity counts and gallery results apply to the runs recorded there. Score
  extraction, independent analytic oracles and full pinned estimators exercise
  different portions of upstream validation. The named test files state which
  reference executes and which tolerances apply.
