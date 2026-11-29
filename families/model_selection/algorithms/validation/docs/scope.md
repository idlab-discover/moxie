# Serial dense cross-validation

Implemented native APIs: `cross_validate`, `cross_val_score`,
`cross_val_predict`, `validation_curve`, `learning_curve`,
and `permutation_test_score`, using the family `TypedScorer`, `FitAdapter`,
`ParameterAdapter`, `ScoreTable`, `FitStatus`, `ErrorPolicy` and
foundation `clone` contracts.

## Explicit typed interface

Calls specialize on an adapter type, e.g. `cross_validate[MyAdapter](...)`.
`CVAdapter` extends FitAdapter with `n_samples`, `input_rows`, `target_rows` and
`metadata_rows`. Adapters can override `validate_metadata` for full-length
checks before scoring or curve evaluation. Input slicing receives both selected rows and training rows so
an adapter can explicitly implement pairwise-kernel indexing. Metadata slicing
must separate sample weights from unsliced options. `TypedScorer` defines the
ownership requirements for its associated input, target and metadata types.

With a `DefaultCVAdapter`, call `cross_validate[A](estimator, X, y, adapter)`
to generate folds from the supplied data and evaluate the adapter's scorer
under the metric name `"score"`. The short form requires default-constructible
metadata. Pass a typed scorer list and matching metric names after the adapter
to evaluate multiple metrics. To route metadata explicitly, supply both
`fit_metadata=` and `score_metadata=`.
Pass `cv=` to override the adapter's folds with a materialized `List[IndexSplit]`.
For bound lists in these overloads, transfer ownership with `scorers^` and
`cv=folds^`, or pass `scorers.copy()` to reuse the scorer list.

Both `cross_validate[A]` and `cross_val_score[A]` also accept a splitter
with a `DefaultCVAdapter`. For grouped scoring, pass
`cv=GroupKFold(3), groups=group_ids.copy()`. The splitter must implement
`CrossValidator` for an `Int` sample count and return a `SplitCursor`.
Each call generates folds once on the current rows, preserves their order,
and checks the count against `get_n_splits`. The estimator target is forwarded
when its type matches the splitter target type and is copyable. If the types
differ, supply `split_target=` for a splitter that requires labels, for example
an Int64 vector for `StratifiedKFold`. This argument affects only the split.
Pass owned groups and split targets with `^` to transfer them, or use `.copy()`
to retain them. Fit and score metadata can still be supplied independently.

The positional overload accepts any `CVAdapter` with a scorer list, metric names,
folds, fit metadata and score metadata. All scores follow the supplied scorer's
higher-is-better convention.

`cross_validate` fits one independent unfitted clone per fold, then calls every
scorer on that fitted clone. It returns `CVResult`: a ScoreTable with candidate
axis length one, a status record per fold, and optional estimator/index lists.
`return_train_score`, `return_estimator` and `return_indices` default to False.
Absent options remain None. Timings use a monotonic clock; fit_time measures
adapter.fit itself (excluding row materialization), and score_time measures test
scoring only. Failed fits have zero score_time.

Default `error_score` is `ErrorPolicy(False, NaN)`. For raising behavior pass
`ErrorPolicy(True, 0)`; the numeric field is then ignored. Fit failures fill all
metrics, individual scorer failures fill only that scorer, and diagnostics are
owned strings. All-fit failure raises. The private search entry point can defer this check
until all candidates have been evaluated; the public CV behavior is unchanged. Warning emission is not implemented.
Original estimators stay unchanged, including when already fitted.

`cross_val_score` accepts one typed scorer and returns a Float64 vector.
With a `DefaultCVAdapter`, call `cross_val_score[A](estimator, X, y, adapter)`
to use the adapter's default scorer, fold generation and default-constructed
metadata. Supply both `fit_metadata` and `score_metadata` as keywords for explicit
metadata, and pass `cv=` with a splitter or materialized folds to override fold generation.
Use `scoring=` to supply a typed scorer of the adapter's associated scorer type.
The [dense adapter](../../search/docs/search.md) supplies five unshuffled
folds with classifier-aware stratification.

With a dense adapter specialized on `moxie.metrics.NamedScorer`,
`cross_validate` and `cross_val_score` accept a registered scorer name
directly.
This example uses `List[Float64]` targets and Float64 array weights.

```mojo
comptime Adapter = DenseSupervisedAdapter[Model, List[Float64], S=NamedScorer[Model]]
var scores = cross_val_score[Adapter](model, X, y, Adapter(), scoring="precision_macro")
var result = cross_validate[Adapter](
    model, X, y, Adapter(), scoring="precision_macro", return_train_score=True,
)
var multi = cross_validate[Adapter](
    model, X, y, Adapter(), scoring=["recall_macro", "accuracy"],
)
```

The adapter still provides the concrete scorer type and row-selection policy.
Name lookup checks the registry before generating folds or fitting clones.
The string overloads accept omitted folds, a fold list, or a splitter, and
use the same fit and score metadata as the typed scorer overloads.
`cross_validate` stores a string scorer under the metric label `"score"`.
A `List[String]` uses the supplied names as labels in list order, including
for a one-element list. The list must be nonempty and contain distinct registered
names. It accepts the same fold and metadata options as the string overloads.
To assign custom metric labels, supply a typed scorer list with matching names.

To check this composition against pinned scikit-learn, assemble the root
dependency lock and compile the focused fixtures with the locked toolchain.
Set `SKLEARN_PYTHON` to a Python executable that imports the pinned revision
listed in [interfaces](../../../../../docs/interfaces.md).

```bash
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/pipeline/test_named_classification_scoring.mojo -o builds/named_scoring_pipeline
mojo build -O3 --fp-mode=contract=off -I builds/deps families/model_selection/algorithms/validation/tests/named_classification_scoring.mojo -o builds/named_scoring_validation
"$SKLEARN_PYTHON" tests/pipeline/named_classification_scoring_parity.py builds/named_scoring_validation builds/named_scoring_pipeline
```

The parity check compares Float64 scores at an absolute tolerance of
`1e-13` to allow for floating-point rounding in weighted metric aggregation.

For a Float32 or Float64 feature matrix and an estimator implementing
`UnsupervisedScorer`, call `cross_val_score(estimator, X)`. Each fold fits an
unfitted clone and calls its `score(X_test)` with the target omitted. The
result contains five Float64 scores in unshuffled KFold order. Pass `cv=3`
for a different fold count or `cv=folds` with a borrowed `List[IndexSplit]`
for explicit train/test rows. Pass a sample-count splitter as
`cv=KFold(4, shuffle=True, random_state=42)` or
`cv=GroupKFold(3), groups=group_ids.copy()`. A splitter that needs labels can take
`split_target=labels.copy()`. The typed `split_target` and `groups` arguments
are available only with a splitter and are used only to generate folds.
All three fold forms accept `scoring=` with a non-capturing Mojo function
of type `def(Estimator, NDArray[dtype]) thin raises -> Float64`. It receives
the fitted fold clone and the held-out feature rows. Return a higher-is-better
value, for example negative perplexity. Scoring errors follow the typed
`error_score` policy.
Call `cross_validate(estimator, X)` for the typed `CVResult[Estimator]`.
It accepts the same three fold forms, scorer and error policy. The Float64
score table uses the existing `(candidate, fold, metric)` layout with one
candidate and the metric name `"score"`. Use `return_train_score=True` to
score the training rows with the same scorer. Use `return_estimator=True`
and `return_indices=True` to keep the fitted clones and original row indices
in fold order. Each fold also reports fit/score timing and error status.
The explicit adapter API remains available for multiple typed scorers.
These calls select ordinary sample rows. Use an explicit pairwise adapter
when the estimator's input represents sample-by-sample values.

`cross_val_predict` fits independent clones, validates that held-out indices
partition all rows exactly once before fitting, and restores predictions to
original row order. Numeric, String and class-response adapters are described
below. Fit/prediction errors always propagate.

Execution is serial. Adapters can supply fit and score metadata explicitly.
`cross_val_score` and single-scorer `cross_validate` also accept
`metadata=Dict[String, A.ScoringMetadataValue]` when the adapter implements
`RoutedScoringAdapter`. The adapter resolves fit and score requests once
against the original estimator and optional `scoring=` argument. Adapters
with a named scorer type also accept a single scorer name in `scoring=` and
route using the scorer constructed from that name. The
existing scoring path validates the resolved values and slices them for each
fold, using the train subset of score metadata for requested training scores.
`cross_validate` returns the metric under the name `"score"` and supports
`return_train_score`, `return_estimator` and `return_indices`. The dictionary
supports default folds, materialized folds and explicit splitters. Splitter
inputs use `groups` and `split_target`.
Prediction adapters can opt into named fit metadata as described below.
Python parallelism and `pre_dispatch` remain unsupported.
Use [named classification scorers](../../../../../docs/metrics/classification.md#named-classification-scorers)
with the scorer type selected by the adapter. Sparse inputs, slicing and
predictions remain deferred.
Incremental adapters and native SVG displays are implemented as described below.
Concrete Pipeline and search types can be a scorer's `Estimator`, including
`cross_val_score(GridSearchCV(...))`. Scorer-associated value requirements are
declared on `TypedScorer`; evaluated estimators need no search-specific
struct-level bounds. See [search composition](../../search/docs/search.md#composition).

## Out-of-fold predictions

`cross_val_predict[A]` accepts an estimator, X, y, adapter, explicit split list
and fit metadata. An adapter that also implements `DefaultCVAdapter` enables the
short form `cross_val_predict[A](estimator, X, y, adapter)`. This uses
`adapter.default_cv(X, y)` on the original target before class-response encoding.
For sklearn's default policy, supply five unshuffled stratified folds for binary
or multiclass classification and five unshuffled KFold splits otherwise.
Use `cv=` to override fold generation with a materialized list or a splitter,
and `fit_metadata=` for explicit metadata. With a splitter, for example
`cv=GroupKFold(3), groups=group_ids.copy()`, every prediction-adapter capability
accepts the same sample-count, group and split-target conventions described
above for scoring. An explicit splitter works with any prediction adapter.
Its test indices must partition the input rows exactly once.
Omitting metadata requires a default-constructible associated metadata type.
An adapter that implements `RoutedPredictionAdapter` or
`RoutedStringPredictionAdapter` also accepts
`metadata=Dict[String, A.FitMetadataValue]` in place of `fit_metadata=`.
This is the typed counterpart of scikit-learn's `params` for the estimator's
fit request. The adapter resolves the dictionary once using the original
estimator's configuration. The existing prediction path then validates and
slices the result by training fold. Splitter inputs still use the typed
`groups` and `split_target` keywords. With a materialized list or omitted
`cv`, the adapter also implements `DefaultCVAdapter`.

With `DenseSupervisedAdapter`, ordinary `predict` uses the estimator's native
return type. It supports rank-one or rank-two Float32, Float64 and Int64
arrays and lists of `String`, `Int`, `Int64`, `Float32` or `Float64`. Each
prediction is placed at its original sample index. Use `ClassPredictionAdapter`
for class-aligned probabilities and decision values.

Choose one prediction-adapter capability per adapter type so the result type
is unambiguous at compile time:

- Existing `PredictionAdapter`: rank-one/two numeric `NDArray[PredictionDType]`,
  unchanged return type. The adapter's `predict` method selects the native
  estimator operation; the optional public `method` accepts only `"predict"`.
- `StringPredictionAdapter`: `predict` returns the shared `StringTarget`; the
  engine preserves its rank and number of output columns. This also accepts
  only `method="predict"`, and returns an owned `StringTarget`.
- `ClassPredictionAdapter`: requires explicit `method="predict_proba"`,
  `"predict_log_proba"` or `"decision_function"`. Associated `ResponseDType` is
  Float32 or Float64. Unsupported estimator methods must raise in the adapter;
  implementing probability prediction does not require an actual decision method.

All three use `CVAdapter` for feature/target/metadata slicing. Train-square and
test-vs-train pairwise slicing stays explicit. Scorers supply associated types
and prediction never selects or evaluates a scorer. Each fold gets a fresh
unfitted clone, including when the original is fitted. The adapter validates
whole-dataset fit metadata before slicing it along the original training rows.
Rank, row count and output width must remain consistent across folds. No caller
arrays, splits, targets or estimator state are mutated.

Class-response adapters provide three methods:

1. `encode_target(y) -> IndexArray`: encode the full target into sorted,
   contiguous global class codes, preserving rank. Use the supplied
   `encode_prediction_target` overloads for Int64/Float32/Float64 arrays or
   `StringTarget`; these call the shared label owner independently per column.
2. `fit_encoded(mut estimator, X, encoded_y, metadata)`: fit on those global
   codes. Do not renumber the classes within each fold.
3. `response(estimator, X, method) -> ClassResponse[dtype]`: return owned
   `values: List[NDArray[dtype]]`, matching `classes: List[IndexArray]` of fitted
   global codes, and `is_list`. Single-array predictions have exactly one entry
   and `is_list=False`. Multioutput-multiclass predictions use one entry per
   target column with `is_list=True`. A single response matrix for indicator
   targets instead uses output-column IDs as `classes`, as in the reference.

The engine checks sorted, unique, in-range class IDs and aligns missing columns.
Missing `predict_proba` columns receive zero; missing log-probability and
multiclass decision columns receive the response dtype's **smallest finite
value**, not negative infinity. Existing negative infinities in log predictions
are preserved. A decision fold missing classes with at most two fitted classes
raises. Missing-class irregular decision matrices (such as OVO pairwise columns)
also raise. Full-class binary decision vectors and full-class OVO matrices retain
their original shape. No Python missing-class warnings are emitted.

Class methods return `CVClassPrediction[dtype]`, a native adaptation of Python's
array-or-list return: `values` contains restored output arrays and `is_list`
preserves which form the estimator produced. `array()` returns an owned snapshot
for a single-array result and raises for list results. This wrapper avoids
heterogeneous dynamic return types; numeric and String predictions keep their
direct return types. The [runnable example](../examples/cross_val_predict.mojo)
shows a complete DummyClassifier adapter and rare-class probability alignment:

```mojo
var result = cross_val_predict[ClassifierAdapter](
    DummyClassifier(), X, y, ClassifierAdapter(), splits, None,
    method="predict_proba",
)
var probabilities = result.array()
```

The normal typed-CV scope still applies: no sparse assembly, automatic
classifier/scorer discovery, Python metadata routing or dynamic reflection.
For target-less numeric operations, the existing `PredictionAdapter` can select
the operation in its own `predict` implementation; no class alignment is inferred.

## Validation curves

`validation_curve[A]` accepts an adapter implementing both `CVAdapter` and
`ParameterAdapter`. The latter owns `Value` and
`configure(mut estimator, Dict[String, Value])`: apply partial constructor
parameters, reject unknown names, and clone nested estimator configurations.
`SearchAdapter` already includes this capability, so the same adapter works
with curves and grid/random search. Neither the curve engine nor this capability
requires prediction, classifier detection, or a concrete estimator import.

Pass one typed `scoring` value, explicit materialized `cv` splits, fit metadata
and score metadata positionally after the adapter, plus keyword-only
`param_name` and `param_range`. With a `DefaultCVAdapter`, both curve functions
also accept `scoring=` and `cv=` overrides by keyword. Omitted values come
from the adapter. Pass a materialized fold list or a sample-count
`CrossValidator` as `cv=`. A splitter generates one fold list on the current
dataset for all parameter values or training sizes. It follows the same
`groups=` and `split_target=` conventions as cross-validation scoring.
`DenseSupervisedAdapter` uses the estimator's score and five
unshuffled folds, stratified for binary and multiclass classifiers. The keyword
form accepts `fit_metadata=` and `score_metadata=` together or constructs both
when the metadata type is default-constructible. Transfer a materialized fold
list with `cv=folds^` if you have an owned list.

With a `RoutedScoringAdapter`, both curves accept
`metadata=Dict[String, A.ScoringMetadataValue]` as the native counterpart of
scikit-learn's `params`. The adapter resolves fit and score requests once
against the original estimator and optional typed scorer. Each curve validates
the full vectors, then slices them by the rows used for each fit and score.
The dictionary supports omitted folds, a materialized fold list, and a
splitter. Splitter inputs use the typed `groups=` and `split_target=` keywords.

The result is `(train_scores, test_scores)`, two owned Float64 arrays shaped
`(len(param_range), len(cv))`. Values retain their input order, including
duplicates. Each fold evaluates all values before advancing to the next fold,
using one fresh unfitted clone per value. The original estimator, input arrays,
parameter list and split indices are borrowed and remain unchanged. There is
no ranking, best-parameter selection or full-data refit. Storage uses the existing
ScoreTable internally and materializes the two output arrays with NuMojo reshape.

Numeric `error_score` replaces both scores for failed fits; a scoring failure
replaces only the affected train or test score. Even if every fit fails, the
curve returns replacement scores, matching the pinned reference. This differs
from `cross_validate`'s aggregate all-fit-failure error. Default replacement is
NaN; `ErrorPolicy(True, 0)` propagates fit/scoring errors. Configuration, slicing
and invalid-index errors always propagate. Empty parameter ranges and empty
split lists raise a descriptive ValueError-prefixed native Error; Python's
incidental empty-result aggregation exception is not reproduced. Curves return
only scores; warning delivery and diagnostic result extensions are not exposed.

The runnable [example](../examples/validation_curve.mojo) compares a real
DummyRegressor's mean and median strategies:

```mojo
var scores = validation_curve[RegressionAdapter](
    DummyRegressor(), X, y, RegressionAdapter(), R2Scorer(), splits,
    None, None, param_name="strategy", param_range=strategies,
)
# scores[0]: train scores; scores[1]: test scores, indexed by strategy then fold.
```

Run `pixi run test` here to compile and execute the complete example, including
its explicit adapter and fold construction.

With a dense adapter configured to apply the strategy parameter, use:

```mojo
var scores = validation_curve[DenseAdapter](
    estimator, X, y, adapter, param_name="strategy", param_range=strategies,
    cv=GroupKFold(3), groups=group_ids.copy(),
)
```

## Learning curves

`learning_curve[A, size_dtype=DType.float64]` needs only `CVAdapter`. Pass the
estimator, X, y, adapter, one typed scorer, explicit `cv` splits, fit metadata
and score metadata, as with validation curves. Prediction and parameter-setting
capabilities are not required. Targets may be optional or multioutput when the
adapter supports them; pairwise adapters receive the actual training prefix for
both square training kernels and test-vs-training rectangles.
With a `DefaultCVAdapter` whose metadata has a default constructor, the short
form is `learning_curve[DenseAdapter](estimator, X, y, adapter)`.

The keyword `train_sizes` accepts an optional NuMojo vector. With the default
`size_dtype=DType.float64`, values are fractions in `(0, 1]`; specialize with
`DType.int64` for absolute counts. Omitting the vector (native `None`) uses the
five reference fractions from `linspace(0.1, 1.0, 5)`. Fractions are multiplied
by the **first** fold's training length, truncated to integers and clipped to
at least one. Both forms are sorted and deduplicated. Counts must be between
one and that first training length. Later shorter folds use their available
prefix; the returned nominal sizes still refer to the first fold. Longer folds
do not increase the requested sizes.

The result is a `LearningCurveResult`, a typed native adaptation of Python's
variable-length tuple:

- `train_sizes`: owned Int64 vector of sorted unique absolute sizes.
- `train_scores`, `test_scores`: owned Float64 matrices `(size, split)`.
- `fit_times`, `score_times`: optional Float64 matrices of the same shape,
  present only with `return_times=True` (default False).

Evaluation proceeds split-first, then size-first. Every evaluation clones the
original estimator into an unfitted instance; fitted originals and all caller
arrays/splits remain unchanged. Each test fold stays fixed while training uses
nested prefixes. Sample-aligned fit and score metadata follow those exact rows;
unsliced options remain the adapter's responsibility. Timings follow the shared
CV engine: fit time measures adapter fitting, excluding input/metadata
materialization; score time measures held-out scoring, excluding train scoring.
Failed fits have zero score time. Durations depend on the machine and are not
expected to numerically match Python's timings (which also include input slicing).

`shuffle=False` is the default and consumes no RNG draws. With `shuffle=True`,
an integer `random_state` reconstructs a stream each call. The positional form
also accepts a `mut RandomState` immediately after score metadata, which advances
across calls. Each entire training fold is permuted once, before any fits, and all sizes
use prefixes of that permutation. Caller splits are never shuffled in place.
The adopted RNG snapshot has no shared default stream: `shuffle=True` without
an integer seed or explicit mutable stream raises, consistent with this family's
existing splitter adaptation. No local RNG or replacement global stream is added.

Default `error_score` is `ErrorPolicy(False, NaN)`. Failed fits replace both
scores; individual scoring failures replace only the failing side. Unlike
`validation_curve`, **all fits failing raises even with numeric error_score**.
`ErrorPolicy(True, 0)` propagates the first fit or score error. Invalid indices,
slicing errors, malformed/empty size vectors and empty split lists propagate.
A first fold with no training rows and nonfinite fractional sizes explicitly
raise; Python's incidental empty/NaN conversion behavior is not reproduced.
Duplicate removal and partial failures do not emit Python warnings.

`exploit_incremental_learning=True` requires `IncrementalCVAdapter`. It clones
once per fold, passes only each new training chunk to partial_fit, and scores
the accumulated prefix. Adapters receive the full target to establish classes.
Partial-fit failures propagate; numeric error_score applies to scoring failures.
Learning curves accept typed scorers. Sparse data, parallelism, Python routing
and verbosity remain unsupported.

The runnable [learning-curve example](../examples/learning_curve.mojo) reuses the
explicit dense regression adapter from the validation-curve example:

```mojo
var result = learning_curve[RegressionAdapter, DType.int64](
    DummyRegressor(), X, y, RegressionAdapter(), R2Scorer(), splits,
    None, None, train_sizes=sizes.copy(), shuffle=True, random_state=42,
    return_times=True,
)
# result.train_scores[size, fold], result.test_scores[size, fold]
```

## Permutation test scores

`permutation_test_score[A]` accepts the same typed adapter/scorer, explicit split
list and separate fit/score metadata as the other CV functions. Defaults are
`n_permutations=100` and integer `random_state=0`. An overload accepts a mutable
`RandomState` after score metadata. A process-global `None` seed is not exposed
by the adopted RNG snapshot.

With a `DefaultCVAdapter`, use `permutation_test_score[A](estimator, X, y,
adapter, n_permutations=100, random_state=0)`. The dense supervised adapter
supplies five unshuffled folds, with stratification for binary and multiclass
classification targets. Omitted folds are regenerated for the original target
and for each shuffled target. In this form, `groups` restricts the shuffle
within each group. Use a custom provider when the split itself needs groups.
Pass `cv=` for fixed folds or `scoring=` for a typed scorer override.
The short form uses default-constructed metadata. Pass both
`fit_metadata=` and `score_metadata=` to supply metadata explicitly.
The short form takes an integer seed. The positional provider and fold-list
forms also accept a borrowed mutable RNG.

With a `RoutedScoringAdapter`, pass a typed `metadata=` dictionary for the
estimator and scorer requests. The adapter resolves it once before the observed
and permuted evaluations. This form accepts default folds, a materialized list,
or a native splitter. Supply `groups=` separately as `SplitLabels` for the
shuffle and native splitter. Scikit-learn's routed `params["groups"]` goes to
its splitter, while the pinned implementation uses the separate `groups`
argument for shuffling.

Pass a native splitter as `cv=KFold(4)`, `cv=GroupKFold(2)`, or
`cv=StratifiedKFold(2)`. The splitter receives the original targets and then
each shuffled target. A direct splitter uses an integer sample count and
Int64 group codes. `groups=` accepts `SplitLabels` and supplies the same group
memberships to the splitter and the shuffle.

If the adapter and splitter use the same copyable target type, the splitter
receives the current target automatically. For different target types, pass
an optional `split_target=` conversion function. Mojo calls it on the original
target and again on each shuffled target. In this API, `split_target=` takes
a callable.

```mojo
def stratification_target(y: NDArray[DType.float64]) raises -> IndexArray:
    return SplitLabels(y).class_codes()

var result = permutation_test_score[Adapter](
    estimator, X, y, adapter, cv=StratifiedKFold(2),
    split_target=stratification_target, n_permutations=99, random_state=42,
)
```

The returned `PermutationTestResult` contains `score` (the unweighted mean fold
score), an owned Float64 `permutation_scores` vector, and `pvalue`. The latter
is `(count(permutation_score >= score) + 1) / (n_permutations + 1)`. Ties count;
NaN comparisons remain false as in the reference. Fit/scoring errors propagate;
there is no `error_score` replacement policy. At least one permutation is required.

Only target rows are shuffled, always starting from the original targets.
Features, groups and fit/score metadata stay aligned to the original sample
positions. A rank-two target is permuted by whole rows. Optional `groups` takes
`SplitLabels`, preserving sorted numeric or String group order through the shared
label encoder. Each group is independently permuted in original row order;
singleton groups consume no RNG draws. Groups must be rank one and sample-aligned.

A materialized split list has the same semantics as sklearn's fixed iterable CV.
For target-dependent splits such as stratification, implement `PermutationCV`
with associated `Adapter` and `split(mut self, X, y, groups) -> List[IndexSplit]`.
Call `permutation_test_score[YourCV]` with that mutable provider in place of the
list. It is called once for the original targets and once per shuffled target;
its state persists. This deliberately does not freeze stratified folds computed
from the original labels. `FixedPermutationCV[A]` is the list wrapper used by
the convenience overload. Group labels reach the provider unchanged.

The pinned reference clones once per dataset, then refits that clone across its
folds. This is intentionally different from `cross_val_score` and matters for
warm-start estimators. Original fitted/unfitted estimator state stays untouched;
each permutation begins with a new clone. An invalid split list raises before
fitting that dataset. Metadata row selection and pairwise inputs use `CVAdapter`.

See the runnable [permutation example](../examples/permutation_test_score.mojo).
The algorithm follows Test 1 in [Ojala and Garriga (2010)](https://www.jmlr.org/papers/volume11/ojala10a/ojala10a.pdf).
Implicit CV/scorer lookup, Python routing/warnings, parallelism and sparse inputs
remain outside the native interface.

## Validation

The regression scorer probe compares negative MSE, MAE, and RMSE with and
without weights. Cases include Float32 and Float64 targets, multiple outputs,
reversed rows and weights, and a vector scored against a singleton-column
target. The native probe also checks invalid shapes, non-finite input,
zero-sum weights, and unfitted prediction. Use the validation child's assembled
sources, the locked toolchain, and the pinned local sklearn checkout.

```sh
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/neg_mean_squared_error.mojo -o builds/neg_mean_squared_error
python tests/neg_mean_squared_error_parity.py builds/neg_mean_squared_error
```

The probe allows `2e-7` for Float32 and `1e-13` for Float64
to account for reduction rounding. Pass the search child's compiled
`dense_named_scoring.mojo` test as a second argument to check the built-in
adapter against pinned sklearn CV folds and grid-search results.

Run `pixi run build`, `pixi run test`, and `pixi run parity` from this child.
Curve consumers use `-O3`, as these tasks do: on the pinned Mojo 1.0 / NuMojo
combination, reshape fails LLVM masked-gather lowering at `-O0`. The family
public-import curve probe also uses `-O3`; numerical parity disables FP
contraction with `--fp-mode=contract=off`.
Native probes check clone isolation, one fit for multiple metrics, already-fitted
originals, partial/all fit failures, score errors, optional results, weights,
partition rejection, and Float32 matrix prediction restoration. The actual implemented
DummyRegressor, read live from Moxie core (`moxie.dummy`), supplies end-to-end tests.
It is a test dependency only; the generic engine imports no estimator.

Parity executes the original sklearn CV function bodies at revision
4358542a1bd39af2e7e1cbace8b9fed067473c5b with sklearn 1.9.1 infrastructure and
minimal NumPy device adapters, plus the pinned DummyRegressor class. The default
reference interpreter is Moxie's Pixi Python under the Moxie root `.pixi` directory; override
`MOXIE_REFERENCE_PYTHON` with another interpreter providing sklearn 1.9.1.
Python remains oracle-only. The initial fixture compares four fold R2 values and
eight predictions at rtol/atol 1e-13, allowing Float64 reduction rounding; this
small fixture does not establish broad sklearn estimator or classification parity.
Curve parity adds real mean/median strategy sweeps with duplicate values,
fit-only and fit/score weights, numeric/default-NaN all-fit failures and scorer
failures. Float64 score comparisons use rtol=atol=1e-12 for bounded fixtures to
allow reduction rounding. Capability-only probes verify fresh clones,
split-first execution order and per-fold/per-side failures exactly; they are
not implemented estimators. Native tests also check invalid parameters, empty
ranges/splits, bounds, repeat calls and fitted/unfitted original isolation.
Search tests compare both APIs' per-fold scores using one unchanged SearchAdapter.
Learning-curve parity adds default, fractional and integer sizes, duplicates,
unequal fold lengths, strided size input, integer/mutable RNG streams, fit-only
and fit/score weights, and fit/scorer failures. Sizes, probe execution order and
the subsequent RNG word match exactly; real DummyRegressor scores use
rtol=atol=1e-12 for bounded Float64 reduction rounding, with NaNs compared as NaNs.
Native checks also cover optional timing shapes/nonnegative values/failed-fit
zeros, input and original-estimator isolation, invalid sizes and indices, and
explicit incremental-mode rejection. Capability probes exercise a CV-only adapter
with Float32 pairwise kernels and optional/multioutput targets; these probes are
not implemented estimators. These checks do not establish arbitrary-estimator
or sparse parity.
Dense adapter parity also exercises both curve APIs with omitted folds, including
an unweighted Float32 strategy sweep and weighted Float32 learning curves with
exact training sizes. The learning scores allow `rtol=2e-7` and `atol=2e-6` for
rounding in weighted prefixes.
Permutation parity compares real DummyRegressor observed/null scores, exact
p-values and subsequent RNG state for unrestricted, String-grouped, singleton,
weighted and dynamically stratified cases. Lifecycle probes check one clone per
dataset, fold refits, ties, NaNs and early index failures. Score tolerances are
rtol=atol=1e-12 for bounded Float64 reduction rounding.

The focused SVC permutation check runs the gallery's Iris and seeded Gaussian
noise cases, with 1,000 label permutations each. It passes
`cv=StratifiedKFold(2, shuffle=True, random_state=0)` and a converter from the
SVC's `List[Int]` target to the splitter's Int64 target. The oracle uses
pinned validation and splitter code, the pinned Iris data, and the locked
sklearn 1.9.1 SVC. Observed and null accuracies allow `atol=1e-15` and zero
relative tolerance for Float64 averaging. P-values match exactly.

Run the check from the Moxie root with the locked toolchain and assembled
`builds/deps` sources. The Python entry point runs only these two cases.

```sh
validation=families/model_selection/algorithms/validation
mojo build -O3 --fp-mode=contract=off -I builds/deps "$validation/tests/permutation_svc.mojo" -o builds/permutation_svc
python "$validation/tests/parity.py" --svc-permutations-only builds/permutation_svc
```

Prediction parity adds real DummyClassifier String predictions, weighted
probabilities/log-probabilities, multioutput class lists and missing-class binary
folds. Capability-only probes compare Float32/Float64 multiclass decisions,
binary vectors, full-class OVO matrices, multilabel indicator responses and
reference decision errors. Class identities, missing-column sentinels and probe
responses compare exactly; Float64 probability/log values allow rtol=atol=1e-12.
Native tests also cover large Int64 labels, malformed class IDs, unsupported
methods and original estimator isolation. These are not claims of arbitrary
classifier or full sklearn parity.

The dense prediction probe covers Float32 vectors and weighted multioutput
regression, as well as String predictions from a StandardScaler/SVC pipeline
using default stratified folds. The reference uses the pinned CV, DummyRegressor
and Pipeline sources with the locked sklearn wheel's StandardScaler and SVC.
String labels match exactly. Float32 values allow an absolute tolerance of
`5e-7` for mean reduction rounding. Run from the repository root with the
locked toolchain and assembled sources.

```sh
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/pipeline/test_dense_cross_val_predict.mojo -o builds/dense_cross_val_predict
python tests/pipeline/dense_cross_val_predict_parity.py builds/dense_cross_val_predict
```

### SVC permutation timing

Run `--svc-permutations-only` before timing. Use the locked toolchain Python
with `pyperf` 2.10.0 and the same native binary. Each sample runs both gallery
cases in one process pinned to a single logical CPU. Each dataset uses 1,000
permutations, two stratified folds, a linear SVC seeded with 7, and splitter
and permutation seeds of 0. The Gaussian noise features use NumPy's
`RandomState(0)`.

```bash
parity="$validation/tests/parity.py"
mkdir -p benchmarks
out=$(mktemp -d benchmarks/svc-permutations.XXXXXX)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
python "$parity" --oracle --write-svc-permutation-fixtures "$out/data"
cpu=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
options=(--processes 2 --values 2 --warmups 1 --loops 1 --affinity "$cpu"
         --inherit-environ OMP_NUM_THREADS,OPENBLAS_NUM_THREADS,MKL_NUM_THREADS,BLIS_NUM_THREADS
         --name svc-permutations)
python -m pyperf command "${options[@]}" -o "$out/native.json" -- \
  builds/permutation_svc "$out/data/iris" "$out/data/noise"
python -m pyperf command "${options[@]}" -o "$out/sklearn.json" -- \
  python "$parity" --oracle --svc-permutation-reference-only
python -m pyperf compare_to "$out/sklearn.json" "$out/native.json"
```

Times include process startup, input preparation, fitting, scoring and
printing the score vectors and p-values. The native process reads prepared
Float64 fixtures. The reference process checks the oracle revision, loads
pinned functions and Iris data, and generates the same Gaussian features.
Timing excludes compilation and native fixture generation. These measurements
describe end-to-end runtime for these two workloads.

## Native displays and incremental validation

LearningCurveDisplay and ValidationCurveDisplay copy input data, expose typed
mean/population-standard-deviation artist records and write SVG through
`figure_.value().savefig(path)`. Plotting supports train/test/both, score
negation, fill/errorbar/no spread, finite x values and automatic linear/log/symlog
scales. At least two numeric x values and nonempty folds are required.
Arbitrary Python plotting kwargs and axes are unsupported. `plot` mutates
the display and returns None.

Both `from_estimator` factories accept a sample-count splitter through `cv=`
with a `DefaultCVAdapter`. Supply `groups=` for grouped splitting and
`split_target=` when the splitter and estimator use different target types.
When their target types match, the splitter receives an owned copy of the
estimator target by default. Omitted `scoring=` uses the adapter's default
scorer. Supply `fit_metadata=` and `score_metadata=` together to override
defaults, or omit both when the associated metadata type is defaultable.
For example, call
`LearningCurveDisplay.from_estimator[Adapter](model, X, y, adapter, cv=GroupKFold(3), groups=ids.copy())`.
Validation displays also take the typed `param_range=` and numeric `x_values=`
used to plot those candidates. Learning displays take an integer `random_state=`
for repeatable prefix shuffling.

Incremental GaussianNB checks use current Moxie Naive Bayes with pinned local
sklearn function/class bodies for 36 score cells and exact RNG continuation.
Native lifecycle tests cover incremental metadata slicing, clone isolation,
partial-fit propagation and scoring failures. Display tests check copied data,
styles, 12 mean/std values against NumPy's reference formulas, XML escaping
and parsed SVG output. These bounded checks do not establish full plotting
or arbitrary incremental-estimator parity.
