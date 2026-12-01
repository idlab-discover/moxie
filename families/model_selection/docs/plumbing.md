# Model selection plumbing

This family supplies contracts and validation/ownership helpers. Concrete
splitters are owned by `algorithms/splitters` and exported through the verified
assembly. The validation child supplies serial CV engines; the search child supplies
candidate enumeration and serial grid/random search. The family implements
`FixedThresholdClassifier` and `TunedThresholdClassifierCV` in
`_classification_threshold`. Python module boundaries guide future
`_split`, `_validation`, `_search`, `_classification_threshold`, and
`_search_successive_halving` contributions. Private contract modules are a
native adaptation that keeps evaluation independent of concrete estimators.

The threshold module shares fitted class ordering and cutoff-to-label
conversion between fixed prediction and fold scoring. The fold scorer
borrows one response array and calls a typed metric with the held-out targets,
predicted labels and score metadata at each cutoff. It preserves Float32 or
Float64 thresholds and returns Float64 scores. Probability matrices contribute
the positive class column. Binary decision vectors reverse sign when the first
class is positive. The bounds scan combines finite-value validation and
stride-aware response selection without allocating an oriented response copy.
A fold with an empty or nonfinite selected response raises a `ValueError`.

Explicit grids are nonempty rank-one Float32 or Float64 arrays of finite,
nondecreasing cutoffs. The order requirement follows the interpolation
contract. Repeated cutoffs are allowed. The fold scorer and reducer each own
their returned grid and preserve its dtype. Comparisons widen to Float64 when
the response and cutoff dtypes differ. Explicit scoring can evaluate constant
responses, since the supplied cutoffs need not depend on the response range.
Selection still checks each fold's grid endpoints for near equality, as in
scikit-learn, and uses the first maximum of the mean interpolated scores.

## Shared interfaces and layouts

| Owner/module | Interface | Contract |
| --- | --- | --- |
| scaffold / `_indices` | `IndexArray = NDArray[int64]`; `IndexSplit(train, test)` | Rank-one owned indices, original row coordinates. `copy()` deep-copies both buffers; `validate(n_samples)` checks rank and bounds. No implicit sorting or deduplication. |
| scaffold / `_indices` | `SplitCursor.next(mut self) raises -> Optional[IndexSplit]` | Stream owns each yielded pair; `None` ends iteration. Fresh cursors implement repeated traversal. A splitter can use this as `CrossValidator.Splits`; the inherited associated type stays extensible. |
| scaffold / `_evaluation` | `TypedScorer` | Associated `Estimator: BaseEstimator & Deinitable`; `Input`, `Target`, and `Metadata` are `Movable & Deinitable`; `score(self, estimator, X, y, metadata) raises -> Float64`. Fitted estimator and arrays are borrowed. Higher is better; loss adapters negate once. |
| scaffold / `_evaluation` | `EstimatorScore[E, X, Y, Weight=X]` | Calls a `SupervisedScorer` estimator's default score with optional sample weights as score metadata. Specify the concrete input and target types, and the weight type when it differs from the input, so Mojo can verify the lifetimes required by `TypedScorer`. Use the same scorer with validation and search adapters. |
| scaffold / `_evaluation` | `NegMeanSquaredError`, `NegMeanAbsoluteError`, `NegRootMeanSquaredError` | Call `predict` and return a negated uniform-average loss as Float64. Score metadata is an optional same-dtype vector of sample weights. |
| scaffold / `_classification_scoring` | `Accuracy`, `PrecisionMacro`, `RecallMacro`, `F1Macro` | Call `predict` and delegate to Moxie's classification metrics. Supported label representations are Boolean, Int32, Int64, Float32 and Float64 arrays, `StringTarget`, and lists of `Scalar[DType.bool]`, `Int`, `Int32`, `Int64`, `Float32`, `Float64` or `String`. Boolean lists and numeric lists other than `List[Int]` are materialized as vectors. Optional Float32 weight vectors are widened in logical order for the metrics. |
| scaffold / `_evaluation` | `ParameterAdapter: FitAdapter` | Associated copyable `Value`; `configure(mut estimator, Dict[String, Value])` applies partial constructor parameters, rejects unknown names and clones nested estimator values. Shared by search and validation curves. |
| scaffold / `_evaluation` | `FitAdapter` | Associated `Scorer: TypedScorer`; `fit(self, mut estimator, X, y, metadata) raises`. Types are exactly the scorer's associated types. Provides explicit supervised, unsupervised, weighted or other capability dispatch without imposing prediction or probability. |
| validation / `_validation` | `DefaultCVAdapter: CVAdapter` | Supplies a default scorer and materializes omitted folds from the current features and targets. Search adapters inherit the same policy. |
| validation / `_validation` | `RoutedPredictionAdapter: PredictionAdapter` | Resolves a typed dictionary into the estimator's fit metadata once for `cross_val_predict`. The adapter validates keys and requests. The existing prediction path validates and slices the resolved metadata. |
| validation / `_validation` | `RoutedStringPredictionAdapter: StringPredictionAdapter` | Uses the same fit-metadata contract as `RoutedPredictionAdapter` and preserves the native `StringTarget` result. |
| validation / `_validation` | `RoutedScoringAdapter: DefaultCVAdapter` | Resolves a typed dictionary into fit and score metadata once for CV scoring, curves and permutation tests. An optional typed scorer supplies its own requests. The existing scoring path validates and slices the resolved metadata. |
| validation / `_validation` | `_RoutedMultimetricScoringAdapter: RoutedScoringAdapter` | Internal opt-in for typed multimetric `cross_validate`. Resolves fit metadata plus metadata in scorer order. CV checks alignment and whole-dataset shapes, then slices each score vector by fold. |
| validation / `_validation` | `DenseUnsupervisedAdapter` | Selects ordinary Float32/Float64 sample rows and delegates to `fit(X)` and `score(X)` on an `UnsupervisedScorer`. Target and metadata are `NoneType`. Defaults to five unshuffled folds. |
| search / `_search` | `RoutedSearchScoringAdapter: SearchAdapter & RoutedScoringAdapter` | Resolves a typed dictionary for post-fit search scoring. For multimetric search, only the named refit scorer participates. The search validates resolved metadata against the evaluation rows before calling the scorer. |
| search / `_search` | `DenseSupervisedAdapter` | Reuses row selection and supports estimator scoring or a supplied typed scorer for dense supervised estimators. Validates sample weights before fold slicing and defaults to five unshuffled folds, stratified for binary or multiclass classifier targets. |
| search / `_search` | `DenseUnsupervisedSearchAdapter` | Reuses `DenseUnsupervisedAdapter` for fitting, scoring and folds, and applies candidate dictionaries through a typed function. |
| scaffold / `_evaluation` | `clone_fit_score[A: FitAdapter]` | Arguments: estimator, adapter, scorer, X_train, y_train, X_test, y_test, fit_metadata, score_metadata. Calls foundation clone, then adapter fit, then scorer score. Call with explicit adapter type, e.g. `clone_fit_score[MyAdapter](...)`, because associated-type inference is not automatic on the pinned compiler. Returns Float64; every error propagates; original estimator stays borrowed. |
| scaffold / `_results` | `ScoreTable(test_scores, train_scores, metric_names)` | Float64 NuMojo rank-three `(candidate, split, metric)`. Train scores optional with identical shape. Names are unique nonempty owned strings in metric order. `validate()` checks these invariants. |
| scaffold / `_results` | `FitStatus(failed, message, fit_time, score_time)` | One per candidate/split, candidate-major order. Times Float64 seconds; diagnostics owned strings. Status is separate from NaN scores. |
| scaffold / `_results` | `ErrorPolicy(raise_on_error, error_score)` | Explicit raising/numeric policy. Child evaluation handles warnings/all-fits-failed; final refit always raises. No suppression in the lifecycle helper. |
| scaffold / `_results` | `RefitSelector.Results`; `select(self, results) raises -> Int` | Typed callback receives the full child result record, not only scores. Validate index using `validate_refit_index(index, n_candidates)`. |
| scaffold / `_results` | `require_refit(enabled, fitted)` | Clear error for refit=False or missing learned estimator before delegated inference. Compile-time wrapped capability is independently required. |
| scaffold / `_candidates` | `Candidate[Params: Copyable & Deinitable](params, ordinal)` | Constructor configuration, no learned state; nonnegative stable ordinal. Params must implement deep configuration ownership for nested estimators. |
| scaffold / `_candidates` | `ParameterCandidates.Params`; `next(mut self) raises -> Optional[Params]` | Independent configurations in deterministic enumeration order; no generation algorithm here. |
| scaffold / `_candidates` | `ParameterDistribution.Value`; `sample(self, mut random_state: RandomState) raises -> Value` | Typed distribution extension, using the single shared RNG. |

For runtime selection of scorers, use `moxie.metrics.get_scorer[E](name)`
and set the adapter's associated scorer type to `moxie.metrics.NamedScorer[E]`.
See the [classification](../../../docs/metrics/classification.md#named-classification-scorers)
and [regression](../../../docs/metrics/regression.md#model-selection) scorer contracts.

Numerical arrays use NuMojo directly. Feature arrays are Float32/Float64 rank-two
`(sample, feature)`; target arrays retain rank-one or multioutput rank-two shape
and estimator-specific label dtype. Scorer associated types permit nonnumeric
label records, optional targets and explicit metadata records. Metadata must
separate sample-aligned weights from unsliced fit options. A pairwise CV
adapter can use `moxie.multiclass.pairwise_input(estimator)` when configuring
its policy, then call `select_rows(X, rows, columns=train)` in `input_rows` to
copy train-by-train and test-by-train blocks. Keep targets and sample-aligned
metadata on the one-axis row selection path.

Use `NegMeanSquaredError[E, X, dtype]`, `NegMeanAbsoluteError[E, X, dtype]`,
and `NegRootMeanSquaredError[E, X, dtype]` for sklearn's
`"neg_mean_squared_error"`, `"neg_mean_absolute_error"`, and
`"neg_root_mean_squared_error"`, respectively. All three accept Float32 or
Float64 NuMojo vectors and matrices, including strided arrays. A vector and a
one-column matrix are equivalent. Each scorer checks for matching nonempty
shapes and finite values. If supplied, sample weights must align with the rows and have a
nonzero sum. Pass a compile-time `predict=` function taking the estimator and
its input and returning the scorer's dense array when the estimator's
`predict` returns a different type. The
[KernelRidge gallery](../../../notebooks/kernel_ridge/plot_kernel_ridge_regression.ipynb)
uses this hook to select the Float64 arm of its prediction variant.

The scorers compute absolute or squared residuals and weighted terms in the
input dtype, then accumulate in Float64. RMSE takes the square root of each
output's mean squared residual before averaging the outputs. With signed
weights, a negative weighted mean square yields NaN. Numax `subtract` and
`square` require its row-major tensor interface and each allocates a full result. NuMojo's
axis-wise `sum` has singleton-output exclusions. Coordinate reads through
NuMojo `Item` let the scorer reduce one output at a time without residual
buffers and preserve offsets and strides, including for vectors.

Inputs are borrowed and returned arrays move. `.copy()` owns independent data;
`.view()` shares mutation. Element strides and offsets follow the numerical
owner, including negative strides; copying a strided view can copy its entire
backing buffer. Do not retain caller aliases as fitted state. Arrays of score
columns use Float64 regardless of estimator dtype. Lists hold ragged records,
strings, configuration and diagnostics, not replacement dense numeric storage.

Split validation intentionally permits empty arrays, duplicates and overlap:
custom user CV iterables can provide these, and split algorithms enforce their
own stronger rules. `cross_val_predict` must separately verify that test indices
partition all rows exactly once. Ordinary CV and repeated splits must not apply
that partition restriction. Training/test row order must be retained.

## Child result and lifecycle obligations

Validation owns its result record: `scores: ScoreTable` with candidate dimension
one; `status: List[FitStatus]`; optional fitted estimators and optional owned
`List[IndexSplit]` when requested. It exposes sklearn's named score/time/indices
fields through typed accessors. Absent options are `None`, never dummy arrays.
`validation_curve` exposes two Float64 `(parameter, split)` arrays and retains
split-first execution order; numeric failures do not trigger CV's aggregate
all-fits-failed guard. `learning_curve` returns a `LearningCurveResult` with an
owned Int64 training-size vector, Float64 train/test score matrices `(size, split)` and optional fit/score
time matrices. It sorts/deduplicates sizes against the first training fold,
fits fresh clones in split-first order, and raises when all fits fail.
Prediction results restore original row order; class/probability columns follow
the full target class order with explicit missing-class behavior. Numeric
`PredictionAdapter` and `StringPredictionAdapter` return direct arrays/targets;
`ClassPredictionAdapter` uses `ClassResponse` for fitted class codes and returns
`CVClassPrediction` to preserve the single-array versus multioutput-list form.
Global target encoding delegates to the shared label owner before fold fitting.
Curves add train-size or parameter axes before split/metric axes; permutation
results hold
observed score, Float64 permutation vector and p-value. Displays consume these
native data records; Python plotting objects are separate binding work.

Search owns `cv_results_`: ordered `List[Candidate[Params]]`, raw `ScoreTable`,
status records, Float64 mean/std columns `(candidate, metric)`, Int64 rank
columns of that shape, timing columns `(candidate,)`, and typed optional
parameter fields (the native equivalent of masked heterogeneous dictionaries).
Candidates and splits retain enumeration order. Population standard deviation,
unweighted split means, minimum ranks for ties, first candidate on tied rank,
and reference NaN handling belong to its tested aggregation implementation.
Callable refit may access all fields, selects a checked index and omits
`best_score_`. Single-metric refit=False still exposes best index/params/score;
multimetric refit=False does not invent a best candidate. Only successful refit
creates `best_estimator_`; refit trains a fresh selected configuration on all
input data. Failed or repeated fits must not expose stale learned results.
Halving extends results with iteration/resource columns; thresholds preserve
binary class order, response method and positive-label semantics.

The private automatic threshold reducer accepts aligned one-dimensional
fold curves. Each curve stores thresholds in the response dtype and scores
in Float64. The reducer builds a common grid over the fold extrema, linearly
interpolates each fold with endpoint clamping, and selects the first maximum
of the unweighted fold means. Curve producers supply ascending thresholds.
The reducer reports fold ranges that are effectively constant using
scikit-learn's endpoint comparison.

The private threshold fitter consumes materialized folds and a typed label
metric. It fits a fresh classifier for each training subset and evaluates one
response per held-out subset. Fit weights follow the training indices and
score weights follow the held-out indices. The fitter returns an independently
fitted classifier and the selected curve. Refit uses the full data by default.
With one fold and `refit=False`, the returned classifier uses that fold's
training subset. Pairwise inputs use train-by-train and held-out-by-train
blocks, so precomputed kernels can be tuned without passing full-width
matrices to each fold. Explicit grids keep their own dtype. Automatic grids
use the selected response's dtype.

For scoped parity, build `families/model_selection/tests/test_threshold_fit.mojo`
with `-O3 --fp-mode=contract=off -I builds/deps`, then pass its executable to
`families/model_selection/tests/threshold_fit_parity.py` in the pinned
scikit-learn environment. The test compares weighted GaussianNB probability
curves and a precomputed SVC decision curve, including the returned refits.
The SVC oracle forms the kernel blocks from sample IDs with the same pinned
SVC implementation. Float64 curves and refit responses allow an absolute
difference of `2e-12` for floating-point computation across implementations.
Explicit Float32 knots and selected indices match exactly.

Ordinary CV and curves clone before each independent fit. The reference
permutation-test lifecycle instead clones once per original/permuted target and
refits that instance across its folds, including observable warm-start behavior.
Integer seeds reconstruct streams
at reference check_random_state boundaries. Mutable streams advance by explicit
borrow, and RNG context ownership follows foundation.random. Nested estimator
parameters must clone recursively. Return-estimator mode retains each fitted
clone; the scalar helper deliberately discards it, so engines requiring that
option compose the same clone/adapter/scorer calls themselves. Multi-metric
scoring performs one fit and multiple scorer calls, not one refit per metric.

Optional capability constraints remain separate. An unsupervised adapter can
use `Target = Optional[T]`; weights enter only supported typed fit/score
metadata. Scorers that need predict_proba or decision_function require those
traits on their concrete estimator type. A CV-enabled estimator consumes this
plumbing without importing validation's concrete algorithms; validation depends
only on capabilities, which avoids cycles.

## Ownership and dependency map

Each row names the architectural owner; the splitter child now contains concrete
implementations. Validation, validation-curve, learning-curve, candidate and
grid/random-search, permutation-test and fixed thresholds are implemented; threshold tuning and
halving remain queued.

| Child | Public exports | Dependencies |
| --- | --- | --- |
| `algorithms/splitters/` | BaseCrossValidator, BaseShuffleSplit, KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold, TimeSeriesSplit, LeaveOneOut, LeavePOut, LeaveOneGroupOut, LeavePGroupsOut, ShuffleSplit, GroupShuffleSplit, StratifiedShuffleSplit, RepeatedKFold, RepeatedStratifiedKFold, PredefinedSplit, check_cv, train_test_split | model_selection.scaffold |
| `algorithms/validation/` | cross_validate, cross_val_score, cross_val_predict, learning_curve, validation_curve, permutation_test_score, LearningCurveDisplay, ValidationCurveDisplay | scaffold, splitters, dummy.estimators |
| `algorithms/search/` | ParameterGrid, ParameterSampler, GridSearchCV, RandomizedSearchCV | scaffold, validation |
| Family | FixedThresholdClassifier | ordered class labels, classifier capabilities, classification metrics |
| Threshold tuning | TunedThresholdClassifierCV | ordered class labels, classifier capabilities, splitters, classification metrics |
| `algorithms/halving/` | HalvingGridSearchCV, HalvingRandomSearchCV | scaffold, search |

BaseSearchCV, GroupsConsumerMixin and BaseSuccessiveHalving are private reference
implementation classes. Halving is experimentally enabled in Python; a native
child must document explicit opt-in rather than silently claiming default
Python export availability.

## Assembly and native compatibility

`DEPENDENCIES.json` (assembly schema 1) declares live Moxie, numerics, NuMojo,
RNG, labels, mojo-linalg, the shared assembly tool and this scaffold.
`EXPORTS.json` names package exports explicitly. `tools/check.py` invokes the
current `../../../shared/assembly` launcher, which reads every declared source
from its live checkout on each build. There are no revision/hash pins, snapshots
or local assembler; missing sources fail and preserve existing output.

Children add their owned module/export maps and all transitive dependency
declarations, including this family's contracts, to their own manifest. Rebase
relative project paths when creating that manifest. Compile against the one generated
`builds/deps` namespace; never stack partial moxie import roots. Identical
baseline modules use the foundation's baseline markers for deduplication.
Different owners of a module or export are rejected. Relocating an existing
algorithm requires the assembler's explicit ownership override and provenance;
shared helper forks are prohibited. Child source remains in its own src/.

`tests/consumers/a` and `b` are isolated fixtures, not future child projects.
Both assemble two distinct estimator contributions plus these exact shared
modules, compile and execute generic lifecycle, dense norms and seeded RNG.
Their outputs and caches are contained, and separate copies are hash-identical.
Tests also reject missing live sources, conflicting module owners and conflicting
exports. The toolchain is Mojo 1.0.0 / MAX 26.5.0 (Pixi-locked) with live NuMojo.
Manifest changes require both consumer probes again.

Run `pixi run build` and `pixi run test`. Existing foundation/family conformance
checks stay active. These checks establish contracts, not algorithm parity.

## Integrated owner

Source and algorithm children are owned by `moxie/families/model_selection`.
Run the focused commands in [README](../README.md) from Moxie.
`IncrementalCVAdapter` opts into learning-curve partial fitting with full-target
class information; ordinary adapters reject incremental mode. LearningCurveDisplay
and ValidationCurveDisplay own copied data and emit native SVG. They require
at least two x values, numeric validation-curve x coordinates and nonempty folds;
Python axes, arbitrary plotting kwargs and metadata routing remain unsupported.
Display plot mutates in place and returns None. Successive halving remains an
explicit raising declaration. [Threshold tuning](tuned-threshold.md) has a
native dense implementation.
