# Model selection (`moxie.model_selection`, mirrors `sklearn.model_selection`)

`moxie.model_selection` implements all scikit-learn splitters, `check_cv`,
`train_test_split`, typed parameter grids and samplers, serial
`GridSearchCV`/`RandomizedSearchCV`, the cross-validation functions, learning
and validation curves with native SVG displays, permutation tests, and the two
binary threshold classifiers. Only the two successive-halving searches are
missing. Inputs are dense NuMojo `NDArray` (rank one or two; Float32/Float64
features, Boolean/Int32/Int64/Float32/Float64 targets), typed `List` targets,
`StringTarget`, or a `ColumnTable` through a row-selection callback. Scores are
Float64. Indices are rank-one Int64 `IndexArray`. Everything runs serially.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `BaseCrossValidator` | implemented (trait) | Native trait over `CrossValidator` (`split`, `get_n_splits`). |
| `BaseShuffleSplit` | implemented (trait) | Native trait implemented by the shuffle splitters. |
| `KFold` | implemented | Five unshuffled folds by default; seeded shuffle. |
| `StratifiedKFold` | implemented | Binary/multiclass targets only, as in sklearn. |
| `GroupKFold` | implemented | Optional group shuffling. |
| `StratifiedGroupKFold` | implemented | Optional seeded shuffle. |
| `ShuffleSplit` | implemented | Ten draws, test fraction 0.1 by default. |
| `GroupShuffleSplit` | implemented | Five draws, test fraction 0.2 by default. |
| `StratifiedShuffleSplit` | implemented | Ten draws, test fraction 0.1; rank-two labels joined as row strings. |
| `RepeatedKFold` | implemented | Five folds, ten repeats; all folds materialized at `split`. |
| `RepeatedStratifiedKFold` | implemented | Same repetition semantics with stratification. |
| `TimeSeriesSplit` | implemented | `gap`, `test_size`, `max_train_size`. |
| `LeaveOneOut`, `LeavePOut` | implemented | |
| `LeaveOneGroupOut`, `LeavePGroupsOut` | implemented | Groups held out in sorted label order. |
| `PredefinedSplit` | implemented | `test_fold` with -1 for always-train rows. |
| `check_cv` | implemented (adapted) | Returns a tagged `CheckedCV`; fold lists become an `IterableCV` snapshot. |
| `train_test_split` | implemented (adapted) | One to four positional arrays, a same-dtype `List[NDArray]`, a reusable `TrainTestPartition`, or a `List[String]` target. |
| `ParameterGrid` | implemented (adapted) | One statically typed value type per grid. |
| `ParameterSampler` | implemented (adapted) | List spaces sample without replacement; typed distributions sample with replacement. |
| `GridSearchCV` | partial | Serial; multi-metric results, refit by name or custom policy, conditional delegation. No `n_jobs`, callbacks, or search-level `feature_names_in_`. |
| `RandomizedSearchCV` | partial | As grid search, `n_iter=10`, integer seed or caller-owned `RandomState`. |
| `HalvingGridSearchCV` | not implemented | Declared; constructor and methods raise `NotImplementedError`. |
| `HalvingRandomSearchCV` | not implemented | Declared; constructor and methods raise `NotImplementedError`. |
| `cross_validate` | implemented (adapted) | Typed `CVResult` with score table, per-fold status/timings, optional estimators and indices. |
| `cross_val_score` | implemented (adapted) | Float64 fold scores; typed scorer or registered scorer name. |
| `cross_val_predict` | implemented (adapted) | Restores row order; class-aligned `predict_proba`/`predict_log_proba`/`decision_function` through `ClassPredictionAdapter`. |
| `validation_curve` | implemented (adapted) | `(train_scores, test_scores)` shaped `(param, fold)`. |
| `learning_curve` | implemented (adapted) | Typed `LearningCurveResult`; optional timings and incremental mode. |
| `permutation_test_score` | implemented (adapted) | Typed `PermutationTestResult`; grouped shuffling; target-dependent CV. |
| `LearningCurveDisplay` | partial | `from_estimator`, in-place `plot`, SVG through `figure_`. Needs at least two x values. |
| `ValidationCurveDisplay` | partial | Same; numeric x coordinates only. |
| `FixedThresholdClassifier` | partial | Dense binary classifiers; explicit or automatic cutoff. |
| `TunedThresholdClassifierCV` | partial | Dense binary classifiers; CV, holdout fraction, splitter or prefit tuning. |

Supporting exports: `IndexArray`, `IndexSplit`, `SplitCursor`, `SplitLabels`,
`SplitSize`, `TrainTestPartition`, `select_rows`; adapters `CVAdapter`,
`DefaultCVAdapter`, `DenseSupervisedAdapter`, `DenseUnsupervisedAdapter`,
`DenseUnsupervisedSearchAdapter`, `PredictionAdapter`,
`StringPredictionAdapter`, `ClassPredictionAdapter`, `IncrementalCVAdapter`,
`SearchAdapter` and the `Routed*Adapter` traits; scorers `TypedScorer`,
`EstimatorScore`, `Accuracy`, `PrecisionMacro`, `RecallMacro`, `F1Macro`,
`NegMeanSquaredError`, `NegMeanAbsoluteError`, `NegRootMeanSquaredError`;
results `ScoreTable`, `FitStatus`, `ErrorPolicy`, `SearchResults`,
`CVResult`, `CVClassPrediction`, `LearningCurveResult`,
`PermutationTestResult`, `ThresholdCVResults`; search extension points
`ParameterDomain`, `DiscreteDistribution`, `SearchRefit`,
`SearchRefitPolicy`, `PermutationCV`, `FixedPermutationCV`. The family also
provides `moxie.metrics.get_scorer`, `NamedScorer`, `make_scorer` and
`check_scoring` (see [metrics](metrics.md)).

## Usage

```mojo
from moxie.dummy import DummyRegressor as _DummyRegressor
from moxie.model_selection import (
    DenseSupervisedAdapter, GridSearchCV, ParameterGrid, RandomizedSearchCV,
    cross_val_score,
)
from numojo import NDArray, Shape, Item

comptime DummyRegressor = _DummyRegressor[]
comptime Dense = NDArray[DType.float64]
comptime RegressionAdapter = DenseSupervisedAdapter[DummyRegressor]

def configure(mut estimator: DummyRegressor, params: Dict[String, Float64]) raises:
    for key in params.keys():
        if key != "constant":
            raise Error("ValueError: this adapter tunes only constant")
    if "constant" in params:
        var constant = Dense(Shape(1))
        constant[Item(0)] = params["constant"]
        _ = estimator.set_params(constant=Optional[Dense](constant^))

# X: Dense (10, 1), y: Dense (10,)
var grid = Dict[String, List[Float64]]()
grid["constant"] = [0.0, 2.0, 4.0, 5.0, 9.0]
var adapter = RegressionAdapter(configure)
var scores = cross_val_score[RegressionAdapter](DummyRegressor(), X, y, adapter)
var search = GridSearchCV[RegressionAdapter](DummyRegressor(strategy="constant"), grid, adapter)
_ = search.fit(X, y)
print(search.best_params_()["constant"], search.best_score_())
var random = RandomizedSearchCV[RegressionAdapter](
    DummyRegressor(strategy="constant"), ParameterGrid[Float64](grid), adapter,
    n_iter=3, random_state=42,
)
_ = random.fit(X, y)
```

Splitters take a sample count and return a cursor; labels convert implicitly to
`SplitLabels`:

```mojo
var y: List[String] = ["spam", "ham", "ham", "spam"]
var folds = StratifiedKFold(2).split(4, y=y)
var parts = train_test_split(X, y, random_state=0, stratify=y)
```

## Differences from scikit-learn

- **Adapters instead of duck typing.** CV functions and searches are
  specialized on an adapter type (`cross_validate[A](estimator, X, y, adapter)`).
  The adapter owns row selection for inputs, targets and sample-aligned
  metadata, the default scorer, default folds and (for search and
  `validation_curve`) a typed `configure(mut estimator, Dict[String, V])`
  function that applies candidate parameters and rejects unknown names.
  `DenseSupervisedAdapter[E, Y, dtype, V, weight_dtype, S]` covers ordinary
  dense supervised estimators; its default CV is five unshuffled folds,
  stratified for binary/multiclass classifier targets (`n_splits=` changes the
  count, `classifier=True` forces the classifier policy for wrappers). Pairwise
  (precomputed-kernel) inputs need a custom adapter using
  `select_rows(X, rows, columns=train)`.
- **Typed scorers.** A scorer is a type (`S=` on the adapter) or an instance
  passed as `scoring=`. With a `NamedScorer`/`ClassificationScorer` adapter,
  `scoring="precision_macro"` or a list of names works. Unsupervised
  estimators can use a noncapturing `def(Estimator, NDArray[dtype]) -> Float64`
  as `scoring=`. All scores are higher-is-better.
- **Fit and score metadata are explicit.** Pass `fit_metadata=` and
  `score_metadata=` (rank-one weight arrays), or a typed
  `metadata=Dict[String, ...]` dictionary when the adapter implements a
  `Routed*` trait. Splitter inputs use separate `groups=` and `split_target=`
  keywords. There is no generic Python metadata routing.
- **Splitters.** `split(n_samples, y=..., groups=...)` returns a `SplitCursor`
  whose `next()` yields `Optional[IndexSplit]`. Shuffle and repeated splitters
  materialize all folds (and consume all RNG draws) when `split` is called.
  Labels are accepted as Boolean/Int32/Int64/Float32/Float64 arrays or
  `List[String]` via `SplitLabels`; a bare list literal is not accepted
  (declare `var y: List[String] = [...]`). Splitters that ignore `y` take
  `y=None` or Int64. NaN/infinite labels and rank-two groups raise.
- **No hidden global RNG.** An integer `random_state` restarts the stream on
  each call. For `random_state=None`, pass an application-owned
  `RandomState` to the dedicated overload (for example `KFold.split(n, rng)`,
  `RandomizedSearchCV.fit(X, y, fit_metadata, score_metadata, rng)`,
  `learning_curve(..., rng)`); otherwise shuffling without a seed raises.
- **Sizes.** `SplitSize(3)` is a count, `SplitSize(0.25)` a fraction.
  `train_test_split` returns statically typed tuples; for more than four
  heterogeneous inputs use `train_test_split(n_samples=..., ...)` to get a
  `TrainTestPartition` and call `.apply(array)` per input.
- **Result records instead of dicts and tuples.** `cv_results_()` is a
  `SearchResults[V]` (`ScoreTable` `(candidate, split, metric)`, per-fold
  `FitStatus`, mean/std/rank columns, `parameter(name)` with `None` for absent
  conditional parameters). Ranks are Int64 (sklearn: Int32). Learned search
  values are accessor methods: `best_index_()`, `best_params_()`,
  `best_score_()`, `best_estimator_()` (a borrow), `n_splits_()`,
  `multimetric_()`, `scorer_()`, `refit_time_()`, `classes_()`,
  `n_features_in_()`. `cross_val_predict` class methods return
  `CVClassPrediction` (`.array()` or per-output `values`).
- **Error policy.** `error_score` is `ErrorPolicy(False, NaN)` by default;
  `ErrorPolicy(True, 0)` propagates errors. Custom refit selection is a
  compile-time `SearchRefitPolicy` type.
- **Parameters.** Search `get_params()` returns a typed `SearchParams`;
  nested updates go through the record. A stored splitter type is a
  compile-time parameter (`GridSearchCV[A, CV=GroupKFold](..., cv=GroupKFold(3))`).
- **Displays** produce typed artist records and SVG
  (`display.figure_.value().savefig(path)`), not matplotlib objects. `plot`
  mutates in place and returns `None`.
- **Threshold classifiers.** `pos_label` is typed to the estimator's label
  representation (e.g. `Int64(-3)`, `String("approved")`). Tuned threshold
  scoring is a named objective or a noncapturing callback; named score weights
  use `set_tuning_score_request(...)`. `classes_()` and
  `get_n_features_in()` are methods. `FixedThresholdClassifier` respects
  `FrozenEstimator` (see [frozen](frozen.md)): fitting the wrapper does not
  refit a frozen child.
- **Permutation tests** clone once per dataset and refit that clone across
  folds, matching the reference. Target-dependent CV is a `PermutationCV`
  provider called once per shuffled target; a splitter's `split_target=` is a
  conversion callable here.
- Python warnings are not emitted (diagnostics are stored on result records);
  `n_jobs`, `pre_dispatch`, `verbose` and Python callbacks are not available.

## Known gaps and numerical limits

- Successive halving (`HalvingGridSearchCV`, `HalvingRandomSearchCV`) is not
  implemented.
- No sparse inputs, sparse row slicing or sparse prediction assembly.
- Rank-two Float32 stratification labels raise (NumPy and Mojo format the
  row keys differently); convert to Float64. Object, mixed and nullable label
  arrays have no counterpart. Arrays above rank two are not split.
- `ParameterGrid` values share one static type per grid; heterogeneous values
  need a user-defined tagged record. Python/SciPy distribution objects are not
  accepted; implement `ParameterDistribution`.
- Search does not expose `feature_names_in_`; read other learned attributes
  through `best_estimator_()`. Search structs do not declare the
  `InverseTransformer` trait, though `inverse_transform` is available.
- `learning_curve` raises when all fits fail even with a numeric
  `error_score`; `validation_curve` returns replacement scores, as in the
  reference. Empty parameter ranges, empty fold lists and nonfinite size
  fractions raise explicit `ValueError`s.
- `cross_val_predict` missing-class columns: zero for probabilities; the
  dtype's smallest finite value (not `-inf`) for log probabilities and
  multiclass decisions. A fold missing classes with at most two fitted
  classes, or an irregular (OvO) decision matrix with missing classes, raises.
- Displays require at least two numeric x values; categorical validation
  parameters and single-point curves are not supported.
- Threshold classifiers are binary only. `TunedThresholdClassifierCV`
  supports the documented scorer names; Float32 regression-style objectives
  are evaluated in Float64 and can differ in the last digits. Splitter groups
  use `groups=`; there is no named group request.

## Internal structure

- `families/model_selection/src/moxie/model_selection/`: shared contracts
  (`_base`, `_indices`, `_evaluation`, `_results`, `_candidates`),
  classification scorers and scorer factory, threshold classifiers
  (`_classification_threshold`) and the halving declarations (`_api`).
- `families/model_selection/algorithms/splitters/` (`_split.mojo`),
  `algorithms/search/` (`_search.mojo`, `_search_parameters.mojo`) and
  `algorithms/validation/` (`_validation.mojo`, `_plot.mojo`).
- Shared estimator contracts: [interfaces](interfaces.md).

## Notebooks

- [plot_cv_indices.ipynb](../notebooks/model_selection/plot_cv_indices.ipynb)
- [plot_nested_cross_validation_iris.ipynb](../notebooks/model_selection/plot_nested_cross_validation_iris.ipynb)
- [plot_permutation_tests_for_classification.ipynb](../notebooks/model_selection/plot_permutation_tests_for_classification.ipynb)
