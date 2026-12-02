# Feature selection (`moxie.feature_selection`, mirrors `sklearn.feature_selection`)

All 19 public names of `sklearn.feature_selection` have dense, pure-Mojo
implementations: variance filtering, the six univariate selectors and their
scoring functions, mutual information, model-based selection
(`SelectFromModel`), recursive elimination (`RFE`, `RFECV`), greedy sequential
selection, and the public `SelectorMixin`. Features are rank-2 NuMojo
`NDArray[DType.float32]` or `NDArray[DType.float64]` (samples in rows, any
strides). Transforms and inverse transforms keep the input dtype. Statistics
(scores, p-values, variances, MI) are Float64. Sparse input is not supported.

## Public API

| Name | Status | Key notes |
| --- | --- | --- |
| `SelectorMixin` | implemented | Native trait. Implement `dtype` and `_selection_state() -> SelectionState`. You get `get_support`, `transform`, `inverse_transform`, `get_feature_names_out`. |
| `VarianceThreshold` | implemented | Population variance in Float64, NaN-aware. Strict `>` threshold, default `0.0`. `variances_()`. Changing `threshold` updates support without refitting. |
| `SelectKBest` | implemented | `k=SelectionParameter(10)`. `SelectionParameter("all")` keeps all features. Oversized counts keep all features and record a fit warning. |
| `SelectPercentile` | implemented | `percentile: Float64 = 10`. Fractional percentiles and boundary ties follow sklearn. |
| `SelectFpr` | implemented | `alpha=0.05`, strict p-value cutoff. The scorer must supply p-values. |
| `SelectFdr` | implemented | `alpha=0.05`, Benjamini–Hochberg step-up. Needs p-values. |
| `SelectFwe` | implemented | `alpha=0.05`, Bonferroni cutoff. Needs p-values. |
| `GenericUnivariateSelect` | implemented | `mode="percentile"`, `param=SelectionParameter(Float64(1e-5))`. Supports all five modes. |
| `chi2` | implemented | Nonnegative features. Labels can be numeric, exact Int64, `StringTarget`, or binary indicator matrices. Returns `ScoreResult`. |
| `f_classif` | implemented | ANOVA F over native labels. Returns `ScoreResult` with constant-feature warnings. |
| `f_oneway` | implemented | `f_oneway(groups: List[...])` instead of variadic arrays. Returns `ScoreResult`. |
| `f_regression` | implemented | `center=True`, `force_finite=True`. Returns `ScoreResult`. |
| `r_regression` | implemented | Signed correlations with `center`/`force_finite`. Returns only an array. |
| `mutual_info_classif` | implemented | Discrete/continuous/mixed features, numeric/Int64/`StringTarget` labels. Columns can be scored in parallel. Requires `mut X`. |
| `mutual_info_regression` | implemented | Float32/Float64 targets. Same options as the classifier variant. |
| `SelectFromModel` | implemented | Wraps a model in a typed adapter (see below). Supports numeric/mean/median/scaled thresholds, `MaxFeatures` or a policy limit, prefit, sample weights, and conditional `partial_fit`. |
| `RFE` | implemented | Count/fraction selection and step via `FeatureCount`. Forwards predict/score/proba/decision/classes when the adapter supports them. |
| `RFECV` | implemented | CV over RFE paths with typed/named scoring, materialized folds and parallel folds. `cv_results_()` returns sklearn-named columns. |
| `SequentialFeatureSelector` | implemented | Forward/backward greedy selection with count/fraction/`"auto"`+`tol`, typed/named scoring and parallel folds. No final estimator and no prediction. |

Native support names exported alongside the sklearn API:

- Results and state: `ScoreResult`, `SupportResult` (`Variant[List[Bool], List[Int]]`), `SelectionState`.
- Extension traits: `FeatureSelector`, `SupervisedSelector`, `UnsupervisedSelector`, `UnivariateScorer`, `SelectionPolicy`, `ImportanceProvider`, `SelectionEstimator`, `IncrementalSelectionEstimator`, `SelectionClassLabels`, `FeatureLimitPolicy`, `SequentialAdapter`.
- Scorers: `BuiltinScorer` and `ConfiguredScorer` (univariate), `MutualInfoScorer`.
- Typed parameters: `SelectionParameter`, `SelectorParams`, `ModelThreshold`, `MaxFeatures`, `SelectFromModelParams`, `FeatureCount`, `RFEParams`, `RFECVParams`, `RFECVResults`, `RFECVResultColumn`, `SequentialCount`, `SequentialCV`, `SequentialParams`, `DiscreteFeatures`.
- CV adapter: `DenseSupervisedCV`, `EstimatorCVScore`.
- Model adapters (for SelectFromModel, RFE and RFECV):
  - Generic: `DenseFeatureImportance` (any `FeatureImportancesProvider`, or a compile-time `coefficients=` accessor).
  - Linear regressors: `LassoImportance`, `ElasticNetImportance`, `LinearRegressionImportance`, `BayesianRidgeImportance`, `RidgeImportance`, `RidgeCVImportance`, `LassoCVImportance`, `ElasticNetCVImportance`, `MultiTaskLassoImportance`, `MultiTaskElasticNetImportance`, `MultiTaskLassoCVImportance`, `MultiTaskElasticNetCVImportance`.
  - Least-angle and OMP: `LarsImportance`, `LassoLarsImportance`, `LarsCVImportance`, `LassoLarsCVImportance`, `LassoLarsICImportance`, `OrthogonalMatchingPursuitImportance`, `OrthogonalMatchingPursuitCVImportance`.
  - Linear classifiers: `LogisticRegressionImportance`, `LogisticRegressionCVImportance`, `RidgeClassifierImportance`, `RidgeClassifierCVImportance`.
  - SVMs: `LinearSVCImportance`, `LinearSVRImportance`, and `SVCImportance`, `NuSVCImportance`, `SVRImportance`, `NuSVRImportance` (linear kernel only).
  - Trees: `DecisionTreeClassifierImportance`, `ForestImportance`.
  - Incremental: `IncrementalPCAImportance` and `IncrementalPCAUpdateParams`.

## Usage

Univariate selection:

```mojo
from moxie.feature_selection import BuiltinScorer, SelectKBest, SelectionParameter

var selector = SelectKBest(BuiltinScorer("f_regression"), k=SelectionParameter(2))
selector.fit(X, y^)
var selected = selector.transform(X)
var restored = selector.inverse_transform(selected)
```

`BuiltinScorer[dt, target_dt, target_type]` accepts the names `f_classif` (the
default), `chi2`, `f_regression` and `r_regression`. Use
`BuiltinScorer[DType.float32, DType.int64]("f_classif")` for Float32 features
with Int64 labels, or `target_type=StringTarget` / `List[String]` / `List[Int]`
to share a label list with a downstream classifier in a `Pipeline`.

Model-based selection and recursive elimination:

```mojo
from moxie.linear_model import Lasso
from moxie.feature_selection import (
    SelectFromModel, LassoImportance, ModelThreshold, MaxFeatures,
    RFECV, DenseSupervisedCV,
)

var sfm = SelectFromModel(
    LassoImportance(Lasso(alpha=0.1)),
    threshold=ModelThreshold(String("1.25*mean")),
    max_features=MaxFeatures(5),
)
sfm.fit(X, y.copy())

comptime CV = DenseSupervisedCV[LassoImportance[DType.float64]]
var rfecv = RFECV[CV](LassoImportance(Lasso(alpha=0.1)))
rfecv.fit(X, y)
var counts = rfecv.cv_results_()["n_features"][List[Int]].copy()
```

## Differences from scikit-learn

- **Typed configuration.** Python unions become tagged variants:
  `SelectionParameter = Variant[Int, Float64, String]`,
  `ModelThreshold = Variant[Float64, String]`,
  `FeatureCount = Variant[Int, Float64]`,
  `SequentialCount = Variant[String, Int, Float64]` and
  `DiscreteFeatures = Variant[String, Bool, List[Bool], List[Int]]`.
  `MaxFeatures()` means None. A data-dependent limit is a
  `FeatureLimitPolicy` type, so it is fixed at compile time.
- **Adapters instead of reflection.** Model-based selectors take a typed
  `SelectionEstimator` adapter rather than an arbitrary estimator. Use
  `importance_getter` values `"auto"`, `"coef_"`, `"feature_importances_"`
  or `"components_"`. Dotted attribute paths and Python callables are not
  interpreted. Custom importances belong in an adapter's `importances(getter)`
  method or in a `DenseFeatureImportance[..., coefficients=fn]` accessor.
- **CV wrappers are parameterized by a CV adapter type.** `RFECV[CV]` and
  `SequentialFeatureSelector[CV]` take a `DenseSupervisedCV[Estimator, dtype,
  Scorer]` (or custom `SequentialAdapter`). `cv` is a `SequentialCV`: a fold
  count, `None` (5 folds), or a snapshot of `List[IndexSplit]`. Stateful
  splitter objects are not accepted. Materialize their splits instead.
  Named scoring needs `NamedScorer[Model]` as the adapter's scorer type.
- **Results.** Scorers return `ScoreResult` rather than a `(scores, pvalues)`
  tuple. `get_support(indices)` returns `SupportResult`. `cv_results_()`
  returns `RFECVResults`, a dictionary of `RFECVResultColumn` variants
  (`List[Int]`, Float64 arrays, `List[List[Bool]]`, `List[List[Int]]`).
- **Lifecycle.** `fit` and `set_params` mutate in place and return a mutable
  borrow. A failed fit preserves the previous fitted state. Learned
  attributes are owned accessors (`scores_()`, `support_()`, `ranking_()`,
  `estimator_()`, ...). `get_params()` returns a typed record (`SelectorParams`,
  `RFEParams`, ...). `clone` is unfitted. All fits clone the wrapped adapter,
  including RFE's final refit.
- **Names.** `fit_named(X, y, names)` records feature names. A bare empty
  `List[String]` means "no names". An `Optional` list must match the fitted
  width. All selectors implement `FeatureNamesOut` for `ColumnTransformer`.
- **Output.** `set_output(transform="table")` plus `transform_output` /
  `fit_transform_output` return `Variant[NDArray, ColumnTable]`.
  `transform_table` returns a table directly. Plain `transform` always returns
  an array. This works when the selector is the last step of a
  transformer-only `Pipeline`.
- **Warnings** are recorded in `fit_warnings: List[FitWarning]` (oversized
  counts in SelectKBest/RFE/RFECV) or `ScoreResult.warnings` (ANOVA constant
  features). No warning is emitted for an empty selection or during
  transform.
- **Metadata.** Sample weights are explicit `sample_weight=` arrays. Separate
  scoring weights go through `fit_named`: RFECV takes
  `fit_named(X, y, names, sample_weight=..., score_metadata=...)` and SFS takes
  `fit_named(X, y, names, fit_metadata=..., score_metadata=...)`. Adapters that expose fit/score requests
  (e.g. `LinearSVCImportance`) also accept a typed
  `metadata: Dict[String, NDArray]` for routed weights in SelectFromModel and
  RFE. Arbitrary `**fit_params` are not supported.
- **Mutual information.** `random_state` is `Optional[Int]`, or a mutable
  `RandomState` in the standalone functions. `copy=False` overwrites
  continuous Float64 columns of the caller's `X`, which is why the functions
  take `mut X`. `MutualInfoScorer` never mutates its input.
- **Parallelism.** `n_jobs` uses native CPU threads (MI columns, RFECV/SFS
  folds). `None` and `1` run serially, negative values count back from the
  logical CPU count, and `0` raises. Results match serial runs exactly.

## Known gaps and numerical limits

- No sparse input, importances or output. Nothing is densified implicitly.
- No Python metadata routing, pandas/Polars output, warning transport, or
  grouped-CV/splitter-request forwarding in RFECV and SFS.
- p-value policies (`SelectFpr/Fdr/Fwe`, p-value modes of
  `GenericUnivariateSelect`) raise when the scorer has no p-values (e.g.
  `MutualInfoScorer`). The MI scores are still recorded.
- Near-tied scores can select different features than sklearn after
  floating-point reduction rounding. This applies to the K-best cutoff, the
  RFECV feature count (especially Float32 models), SFS candidates and MI
  neighbor-count ties. Ties are otherwise broken by original column order.
- Univariate statistics are always Float64. sklearn's per-scorer dtype
  promotion is not reproduced.
- `SelectFromModel.partial_fit` exists only for `IncrementalSelectionEstimator`
  adapters. The only one shipped is `IncrementalPCAImportance`, which needs
  `importance_getter="components_"`. Updates follow sklearn's routing-disabled
  path and do not reclone on every batch.
- `threshold_()` for an unfitted ElasticNetCV/LogisticRegressionCV template
  reports the mean even when the fitted model's mask used `1e-5` (matches
  pinned sklearn).
- LARS/OMP adapters fit unweighted (passing `sample_weight` raises).
  `OrthogonalMatchingPursuitCV` needs at least two features
  (`min_features_to_select >= 2`). LassoLarsIC needs `noise_variance` when a
  fit has too few rows.
- Linear-kernel SVM adapters raise when coefficients are requested from a
  nonlinear kernel. `DecisionTreeClassifierImportance` is single-output only
  and has no decision function.
- Mojo 1.x can reject fluent `fit` on some concrete `RFECV` aliases used as
  helper parameters. Use a generic helper
  `def fit_selector[T: SupervisedEstimator](mut s: T, X: T.Input, y: T.Target)`.

## Internal structure

All code is in `src/moxie/feature_selection/`. `_selection.mojo`
(`SelectionState`) holds every mask, gather, scatter and name mapping.
`_contracts.mojo` and `_base.mojo` define the extension traits. Estimators
live in `_univariate_*.mojo`, `_variance_threshold.mojo`, `_mutual_info*.mojo`,
`_from_model.mojo`, `_rfe.mojo` (RFE and RFECV) and `_sequential*.mojo`.
Importance aggregation is in `_model_importance.mojo`. Model adapters are in
`_*_importance.mojo`. `RFE._fit_with_observer` is an internal per-step
elimination hook used by RFECV. Learning itself stays in the wrapped models'
families (see [linear_model](linear_model.md)).

## Notebooks

- [plot_feature_selection.ipynb](../notebooks/feature_selection/plot_feature_selection.ipynb)
- [plot_feature_selection_pipeline.ipynb](../notebooks/feature_selection/plot_feature_selection_pipeline.ipynb)
- [plot_f_test_vs_mi.ipynb](../notebooks/feature_selection/plot_f_test_vs_mi.ipynb)
- [plot_rfe_digits.ipynb](../notebooks/feature_selection/plot_rfe_digits.ipynb)
- [plot_rfe_with_cross_validation.ipynb](../notebooks/feature_selection/plot_rfe_with_cross_validation.ipynb)
- [plot_select_from_model_diabetes.ipynb](../notebooks/feature_selection/plot_select_from_model_diabetes.ipynb)
