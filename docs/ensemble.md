# Ensemble methods (`moxie.ensemble`, mirrors `sklearn.ensemble`)

`moxie.ensemble` implements all 18 scikit-learn ensemble estimators plus a
native `BaseEnsemble`, for dense NuMojo `NDArray` inputs only. Feature dtype is
a compile-time parameter (`feature_dtype`, Float32 or Float64). Forests default
to Float32 features; every other estimator defaults to Float64. Regression
targets, predictions, probabilities and sample weights are Float64. Classifier
labels default to Float64 and can be switched to Int64 or Float32 with
`label_dtype`, or to strings with `string_labels=True` (a
`moxie.utils.multiclass.StringTarget`). All execution is serial.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `BaseEnsemble` | implemented (adapted) | Typed member storage, `len`, indexing and `make_estimator`; no string-keyed `estimator_params` forwarding and no direct iteration. |
| `RandomForestClassifier` | partial | Weighted fit, `predict`/`predict_proba`/`predict_log_proba`, `apply`, OOB, warm start, class weights, multi-output via `multi_output=True`. No `decision_path`, no sparse input. |
| `RandomForestRegressor` | partial | Same forest engine; single or multi-output Float64 targets, OOB, warm start. |
| `ExtraTreesClassifier` | partial | Forest classifier with randomized splits, `bootstrap=False` by default. |
| `ExtraTreesRegressor` | partial | Forest regressor with randomized splits, `bootstrap=False` by default. |
| `HistGradientBoostingClassifier` | partial | Binary/multiclass log loss, sample and class weights, categorical columns, monotonic (binary only) and interaction constraints, early stopping, warm start, staged methods. Named scorers only. |
| `HistGradientBoostingRegressor` | partial | Squared, absolute, gamma, Poisson and quantile losses; same feature set as the classifier. Named scorers only. |
| `GradientBoostingClassifier` | partial | Binary/multinomial log loss and binary exponential loss, subsampling with OOB histories, custom `init`, typed fit monitor, `apply`, staged methods. |
| `GradientBoostingRegressor` | partial | Squared, absolute, Huber and quantile losses; same feature set as the classifier. |
| `VotingClassifier` | partial | Compile-time tuple of named members; hard/soft and weighted voting, transforms, dropped slots. Single-output only. |
| `VotingRegressor` | partial | Compile-time tuple of named members; weighted averaging and per-member transform. Single target. |
| `StackingClassifier` | partial | Out-of-fold member responses, `stack_method="auto"`, passthrough, prefit, default final `LogisticRegression`. No multilabel stacking. |
| `StackingRegressor` | partial | Out-of-fold predictions, passthrough, prefit, default final `RidgeCV`. Single target. |
| `AdaBoostClassifier` | partial | Discrete SAMME with a typed weak learner (default depth-1 tree), staged methods, importances. |
| `AdaBoostRegressor` | partial | AdaBoost.R2 with `"linear"`, `"square"`, `"exponential"` losses, weighted-median prediction, staged methods. |
| `BaggingClassifier` | partial | Row and feature draws, weighted sampling, probability averaging or hard vote, OOB, warm start. Single target. |
| `BaggingRegressor` | partial | Row and feature draws, OOB (single output only), warm start, multi-output if the member supports it. |
| `IsolationForest` | partial | Fit, `fit_predict`, `score_samples`, `decision_function`, `predict` (Int64 -1/+1), contamination offset, warm start. Rejects infinite features. |
| `RandomTreesEmbedding` | partial | Dense one-hot leaf embedding only: fit requires `sparse_output=False`. |

Every concrete estimator has a typed parameter record (`get_params()` /
`set_params(params)`), exported as `<Name>Params` (forests use `ForestParams`,
`RandomTreesEmbedding` uses `RandomTreesEmbedding.Params`). Other exports:
`StackingCV`, `GradientBoostingStage`, `GradientBoostingMonitor`,
`HistGradientBoostingCategoricalFeatures`, `IsolationMaxSamples`,
`IsolationContamination`, and the capability traits `EnsembleClassifier`,
`EnsembleRegressor`, `ProbabilisticEnsemble`, `DecisionEnsemble`,
`StagedPredictor`, `IsolationDetector`, `ForestInspection` (legacy, declares
`decision_path`) and `DenseForestInspection` (`apply` only).

## Usage

```mojo
from moxie.ensemble import RandomForestRegressor
from moxie.base import clone

var model = RandomForestRegressor(100, random_state=42, oob_score=True)
_ = model.fit(X, y)
var prediction = model.predict(X_test)
var leaves = model.apply(X_test)
var unfitted = clone(model)
_ = model.set_params(warm_start=True, n_estimators=150).fit(X, y)
```

Heterogeneous compositions take member types at compile time and names at
construction:

```mojo
from moxie.ensemble import StackingCV, StackingRegressor
from moxie.linear_model import LinearRegression
from moxie.tree import DecisionTreeRegressor

comptime Linear = LinearRegression[DType.float64]
comptime Tree = DecisionTreeRegressor[feature_dtype=DType.float64]
var model = StackingRegressor[DType.float64, Linear, Tree](
    ["linear", "tree"],
    (Linear(), Tree(max_depth=3, random_state=17)),
    cv=StackingCV(4),
    passthrough=True,
)
```

## Differences from scikit-learn

- Feature dtype, label dtype, string labels and forest multi-output are
  compile-time parameters, e.g. `RandomForestClassifier[feature_dtype=DType.float64]`,
  `ExtraTreesClassifier[string_labels=True]`,
  `RandomForestClassifier[multi_output=True]`. Multi-output classifiers return
  lists of per-output `classes_` and probability matrices instead of Python's
  runtime-changing return types. Forests narrow Float64 features to Float32 at
  the boundary, as scikit-learn does.
- Fit returns a mutable borrow (fluent). `clone` copies configuration only;
  `model.copy()` keeps fitted state. Failed fits preserve the previous fitted
  model.
- Learned values that are properties or computed arrays in Python are methods:
  `estimators_()`, `estimator_()`, `estimators_samples_()`, `classes_()`,
  `init_()`, `initial_estimator_()`, `feature_importances_()`,
  `final_estimator_()`, `n_features_in_()`. Learned fields are empty or zero
  before fit rather than absent. Feature importances are also available through
  the `FeatureImportancesProvider` capability (`get_feature_importances()`).
  `estimators_samples_()` returns Int64 indices (sklearn: Int32).
- Forests are not iterable; iterate `model.estimators_()`. `model[i]` (negative
  indices allowed) and `len(model)` work on forests, bagging, AdaBoost and
  isolation forests.
- Union-valued keyword updates take explicit wrappers: `SampleCount`,
  `FeatureCount`, `ClassWeight` from `moxie.tree._classes`, `MaxSamples` from
  `moxie.ensemble._sampling`, `Variant[Int, Float64]` for bagging
  `max_features` and HGB `validation_fraction`, `IsolationMaxSamples` for
  `IsolationForest`. `None` resets nullable forest parameters.
- Randomness: an integer `random_state` restarts the stream on every fit;
  `None` uses Moxie's process-wide stream (`moxie.utils._random`). To use a
  caller-owned `RandomState`, call `fit_with_random_state(X, y, rng)` (forests,
  bagging, AdaBoost; `fit_with_random_state(X, rng)` for isolation forest and
  `RandomTreesEmbedding`) or
  `fit(X, y, random_state=rng)` (classic gradient boosting). The constructor
  seed is left unchanged.
- Voting and stacking members are a statically typed tuple with a parallel name
  list. Drop a slot with `params.dropped` / `dropped=[...]` (sklearn's
  `"drop"`). `estimators_[i]()` and `named_estimators_[i](name)` take a
  compile-time slot index and return an owned snapshot or `None`. The final
  stacking estimator type is set with `Final=...`.
- `VotingClassifier.transform` returns a variant: read
  `result[NDArray[DType.int64]]` in hard mode or
  `result[NDArray[DType.float64]]` in soft mode. Voting keeps label decoding
  internal instead of exposing `le_`.
- `StackingCV` replaces the Python `cv` argument: a fold count, a `KFold` or
  `StratifiedKFold`, a `List[IndexSplit]`, `StackingCV.from_cursor(...)` for
  any other splitter, or `StackingCV("prefit")`.
- Gradient boosting `monitor` is a typed closure
  (`GradientBoostingMonitor`) receiving a `GradientBoostingStage` record, the
  current raw predictions and the in-bag mask; returning `True` stops after
  that stage. Custom `init` estimators are a compile-time `Initializer` type
  parameter. Deprecated `criterion` and column targets report through
  `fit_warnings`.
- `HistGradientBoostingClassifier` `class_weight` dictionaries are keyed by
  position in sorted `classes_` (`Dict[Int64, Float64]`), matching how the
  pinned reference applies them after encoding.
- Histogram and classic gradient boosters, AdaBoost, bagging, isolation forest
  and `RandomTreesEmbedding` accept a numeric `moxie.compose.ColumnTable` and
  record `feature_names_in_` as `Optional[List[String]]`. Histogram boosters
  also take categorical columns from the table (`categorical_features="from_dtype"`,
  name lists, index lists or Boolean masks). `RandomTreesEmbedding` has
  `transform_table`/`fit_transform_table` and `set_output` with `*_output`
  methods.
- Warnings print to stderr as `Category: message` and are kept in
  `warnings_` (forests, bagging, isolation forest), `fit_warnings_` (AdaBoost)
  or `fit_warnings` (gradient boosting).
- `n_jobs` accepts `None` and any nonzero integer but always runs serially.
  `verbose > 1` prints member progress; joblib timing output has no equivalent.
- Python metadata routing is replaced by explicit `sample_weight` arguments.
  Weighted fits raise if an active member cannot take weights; weights are
  never silently dropped.

## Known gaps and numerical limits

- No sparse input or output anywhere; no automatic densification.
  `RandomTreesEmbedding` keeps the sklearn default `sparse_output=True`, which
  raises at fit.
- Forest `decision_path`, partial-dependence recursion and parallel tree
  building are not implemented. Callable OOB scorers are not supported.
- Forest `predict`/`apply` still run after `n_jobs` is set to 0 post-fit;
  scikit-learn raises there. Fit does reject 0.
- Forest `feature_importances_` can differ from scikit-learn in the last
  digits on squared-error fits with NaNs, from a few-ulp difference in tree
  node impurity accumulation. Predictions and structure match.
- Histogram gradient boosting: Python callable scorers are not supported; use
  the documented scorer names. Early stopping uses a 10,000-row stratified (or
  shuffled) subsample for training scores when the split is larger, as in
  scikit-learn. Monotonic constraints are binary-classification only for the
  classifier. Categorical columns allow at most `max_bins` categories, and
  infinities in categorical columns raise.
- Classic gradient boosting requires finite features (except in `apply`). A
  nonfinite stage gradient raises and preserves the previous model.
  `GradientBoostingClassifier` can resolve exact CART gain ties differently
  from scikit-learn (opposite side of a tied partition), which changes
  per-feature importances but not predictions.
- Voting and stacking: single target only, dense array output only, no named
  table inputs, no configurable output containers. Multilabel stacking is not
  supported.
- AdaBoost weak learners must support weighted fit with Float64 weights. A
  first `AdaBoostRegressor` learner with error at least 0.5 yields NaN
  importances, as in scikit-learn. A one-class `AdaBoostClassifier` fit returns
  zero decisions instead of the reference's division-by-zero path.
- Bagging OOB is single-output only (the pinned reference also fails for
  multi-output OOB). Bagging rows without OOB votes get NaN probabilities
  (classifier) or zero (regressor) and a warning.
- `IsolationForest` rejects infinite features, which scikit-learn accepts.
- Python `**kwargs` routing to members, arbitrary member attributes and
  `estimator_params` string forwarding have no equivalent.

## Internal structure

- `src/moxie/ensemble/`: `_forest.mojo` (four public forests over
  `_forest_engine.mojo`, `_sampling.mojo`, `_aggregation.mojo`), `_gb.mojo` /
  `_gb_classifier.mojo`, `_hist_gradient_boosting/` (binning, histogram,
  splitting, grower, predictor, losses, classifier, regressor), `_voting.mojo`,
  `_stacking.mojo` / `_stacking_classifier.mojo`, `_adaboost_*.mojo`,
  `_bagging*.mojo`, `_iforest.mojo`, `_api.mojo` (`RandomTreesEmbedding`).
- Shared records and engine traits are in `_records.mojo`, `_engine_api.mojo`
  and `_plumbing.mojo`; capability traits in `_base.mojo`. Member trees come
  from `moxie.tree` (see [tree](tree.md)); stacking uses
  [model selection](model_selection.md) out-of-fold prediction.
- Shared estimator contracts: [interfaces](interfaces.md); numerical policy:
  [numerics](numerics.md).

## Notebooks

- [plot_adaboost_multiclass.ipynb](../notebooks/ensemble/plot_adaboost_multiclass.ipynb)
- [plot_adaboost_regression.ipynb](../notebooks/ensemble/plot_adaboost_regression.ipynb)
- [plot_adaboost_twoclass.ipynb](../notebooks/ensemble/plot_adaboost_twoclass.ipynb)
- [plot_ensemble_oob.ipynb](../notebooks/ensemble/plot_ensemble_oob.ipynb)
- [plot_forest_importances.ipynb](../notebooks/ensemble/plot_forest_importances.ipynb)
- [plot_forest_iris.ipynb](../notebooks/ensemble/plot_forest_iris.ipynb)
- [plot_gradient_boosting_regression.ipynb](../notebooks/ensemble/plot_gradient_boosting_regression.ipynb)
- [plot_hgbt_regression.ipynb](../notebooks/ensemble/plot_hgbt_regression.ipynb)
- [plot_monotonic_constraints.ipynb](../notebooks/ensemble/plot_monotonic_constraints.ipynb)
- [plot_stack_predictors.ipynb](../notebooks/ensemble/plot_stack_predictors.ipynb)
- [plot_voting_decision_regions.ipynb](../notebooks/ensemble/plot_voting_decision_regions.ipynb)
- [plot_voting_regressor.ipynb](../notebooks/ensemble/plot_voting_regressor.ipynb)
