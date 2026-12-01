# Isotonic regression

`moxie.isotonic` implements `IsotonicRegression`, `isotonic_regression`, and
`check_increasing`. Behavior is based on scikit-learn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. The current
[shared estimator contract](../interfaces.md) defines fluent mutation methods.

## Data and configuration

The estimator traits use `numojo.NDArray[dtype]` with Float64 by default.
Use `IsotonicRegression[DType.float32]` for Float32. Pass X as `(n,)` or
`(n, 1)`, and pass training y and sample weights as `(n,)`. Dense
`score` also accepts y as `(n, 1)`. Predictions and
transformations return a new `(n,)` array of the estimator dtype. The
estimator reads strided views in logical order. It materializes input vectors
with NuMojo's native `NDArray.tolist()` for the existing List-based solver and
uses `numojo.array` to construct results.

Concrete List overloads accept `List[Scalar[dtype]]` and, for the applicable
X arguments, one-column `List[List[Scalar[dtype]]]`. These overloads return
lists for prediction and transformation. Learned thresholds use Lists.
Convert integer or mixed-dtype inputs to the chosen Float32 or Float64 dtype.
Float32 PAVA uses the Float64 solver and rounds before clipping, matching
the SciPy-backed reference.
Tie accumulation and interpolation use the estimator dtype. R² computes
the mean, residuals, weighted squares, pairwise sums and final ratio in that
same dtype. `score` returns the result as a Float64 scalar.
Fit, predict, transform and score require finite, nonempty inputs. X, y and
weights must have matching lengths where supplied.
No input is mutated or retained by reference.

```mojo
var model = IsotonicRegression(
    y_min=0.0, y_max=1.0, increasing="auto", out_of_bounds="clip"
)
_ = model.fit(X, y, sample_weight=weights)
var predictions = model.predict(query)
```

| Parameter | Default | Meaning |
| --- | --- | --- |
| `y_min`, `y_max` | `None` | Optional Float64 lower/upper bounds on fitted targets |
| `increasing` | `True` | Bool or `"auto"`; automatic direction is the sign of Spearman's rank correlation |
| `out_of_bounds` | `"nan"` | `"nan"`, `"clip"`, or `"raise"` for prediction outside the training domain |

Bounds apply after the isotonic fit. Infinite bounds are allowed; NaN bounds
are rejected. As in NumPy clipping, `y_min > y_max` produces the upper bound.
Use floating-point literals for optional bounds (`0.0`, not `0`).

## Estimator methods and state

`IsotonicRegression` conforms to `IsotonicRegressorAPI` and
`WeightedSupervisedEstimator`. The family trait still requires only
`RegressorMixin`, `TransformerMixin`, and `FitTransformer`.

- `fit(X, y)` and `fit(X, y, sample_weight=weights)` mutate in place and return a mutable borrow of the estimator. Both `set_params` overloads do the same, supporting chained calls. Positive
  weights contribute; zero and negative weights are removed, matching the
  reference estimator. At least one positive weight must remain.
- `predict(X)` and `transform(X)` return the same piecewise linear values in
  input order. `fit_transform(X, y)` also accepts the weighted-fit overload.
  Omitting y raises an error. With NDArray, flat List, or one-column List
  inputs, both `fit` and `fit_transform` borrow the weight vector when
  supplied directly. Pass `sample_weight=None` for equal weights or forward
  an `Optional` containing the same vector type as y. The List overloads
  borrow a directly supplied target List as well.
- `score(X, y, sample_weight=None)` computes weighted R². With flat or
  one-column List inputs, pass a borrowed weight List, an `Optional` weight
  List, or `None` for equal weights. Constant targets
  produce 1 for perfect predictions and 0 otherwise; fewer than two samples
  produce NaN. Nonfinite predictions or weights with zero total are rejected.
  For Float32, squared residuals and deviations can underflow or overflow
  even when predictions and targets are finite.
- `get_params(deep=True)` returns an independently owned
  `IsotonicRegressionParams` record. `set_params(params)` replaces configuration;
  parameter changes do not themselves refit or clear learned state.
- Named `set_params` updates support supplied non-None values. To clear a bound,
  set `params.y_min = None` or `params.y_max = None` on the typed record and pass
  it back. For a named direction update use `Increasing(False)` or
  `Increasing(String("auto"))`, importing `Increasing` from `moxie.isotonic`.
- `clone(model)` returns an unfitted model with copied configuration;
  `model.copy()` copies fitted state into independent buffers.
- `get_feature_names_out()` returns `["isotonicregression0"]` after fitting.
- `transform` and `fit_transform` return the same container type as their
  input overload, with NDArray input returning NDArray and List input
  returning List. See the runtime output methods below for container
  selection.

A successful fit replaces `X_min_`, `X_max_`, `X_thresholds_`, `y_thresholds_`,
and `increasing_`. Failed fits preserve the previous valid state. Learned fields
exist before fitting because Mojo structs have fixed fields; they are valid
only when `__sklearn_is_fitted__()` is true. Inference checks fitted state.

`f_(T)` is a native method that evaluates the fitted interpolator without
input clipping. With multiple thresholds, NDArray queries of any rank return
an owned NDArray with the same shape and dtype. Rank-zero output uses NuMojo's
read-only scalar wrapper. Strided queries are read in logical order. NaN
queries return NaN and infinite queries follow the fitted
out-of-bounds behavior. With one threshold, pass a one-dimensional query to
receive the fitted constant at every position. Other ranks raise a Mojo
`Error`, matching the reference callable's rank restriction. Empty accepted
queries return empty output. The List overload accepts a one-dimensional List
and returns a List. `predict` and `transform` accept `(n,)` and `(n, 1)` and
return `(n,)` in both fitted cases.

### Labeled transforms

Use `transform_table(X)` or `fit_transform_table(X, y, sample_weight=weights)`
to return an owned [`ColumnTable`](../compose/named-columns.md). Pass a dense
NDArray, a flat List, or a one-column nested List. When fitting with Lists, pass
flat Lists for the required y and sample weights. Both training output methods
borrow directly supplied weight vectors and accept an `Optional` of the same
vector type. Omit weights or pass `None` for equal weights. Each table has shape
`(n, 1)`, preserves the estimator dtype and input row order, and names the column
`isotonicregression0`. The explicit table methods give the labeled result a
static Mojo type. Rows are indexed by position.

For runtime selection with any of those input forms, call
`model.set_output(transform="table").fit_transform_output(X, y,
sample_weight=weights)` and `model.transform_output(X)`. These methods return
`IsotonicRegression[dtype].TransformOutput`, a Mojo variant containing
`ColumnTable[dtype]` in `"table"` mode or a rank-one `NDArray[dtype]` in
`"default"` mode. Use `isa[ColumnTable[dtype]]()` to check the active type
and `result[ColumnTable[dtype]]` to access that arm. The initial mode is
`"default"`. Omit `transform` or pass `None` to retain the current mode.
Clone and fitted copies carry the mode. Pandas, Polars and unknown modes
raise a Mojo `Error` at the setter.

`IsotonicRegression` implements `moxie.base.LabeledTransformer` and
`moxie.base.ConfigurableTransformOutput`. A supervised pipeline ending in
isotonic regression exposes both output interfaces, including when the final
estimator is itself a supervised pipeline.

```mojo
var pipe = make_pipeline(StandardScaler(), IsotonicRegression())
var training = pipe.set_output(transform="table").fit_transform_output(X, y.copy())
var projected = pipe.transform_output(X_query)
```

Pipeline applies the selection to the final step. Intermediate steps exchange
statically typed values. Pass `metadata` to `fit_transform_output` to route
sample weights while producing the selected output.
`fit_transform_table(X, y.copy())` and `transform_table(X_query)`
return the `isotonicregression0` column directly. Pipeline takes the required
target as an optional value. Pass `y.copy()` to keep the original array or
`y^` to transfer it.

## Ordering, ties, and boundaries

Fit sorts observations by X, then by y. Duplicate X values are replaced by
their weighted mean targets and total weights, using the reference absolute
resolution tolerance of `1e-15` (Float64) or `1e-6` (Float32), measured
from each group's first X. The PAVA solver follows SciPy's pooling order.
It merges violating observations ahead of the current block before merging
earlier blocks, retaining the Float64 weighted sum during both steps.
Float32 results round back to the estimator dtype before applying bounds.
The estimator removes interior points from constant plateaus and retains both
endpoints for interpolation.

For `increasing="auto"`, average ranks handle ties. Direction is determined
from all original samples, before weight filtering. Zero rank correlation
selects increasing; an undefined correlation (constant input or singleton)
selects decreasing.

After fitting, read `model.fit_warnings` for the reference warning categories
and messages in occurrence order. An automatic fit can record
`ConstantInputWarning` and a `UserWarning` about the 95% Spearman confidence
interval. A successful refit replaces the records, a failed fit preserves
them, and a fitted copy owns its own records. Unfitted clones start empty.
See the [shared fit-warning contract](../interfaces.md#fit-warnings).

Prediction interpolates between retained thresholds and handles out-of-range
inputs according to `out_of_bounds`. Float64 returns the fitted value at an
exact knot. Between knots it follows NumPy's slope-based calculation, retrying
from the right endpoint if the first estimate is NaN. If both estimates are NaN
and the fitted values are equal, it returns their common value.
Float32 follows SciPy's normalized-distance blend, using the
interval to the left at an interior knot. At extreme Float32 feature ranges,
the interval width can overflow and the blend can produce zero or NaN.
A single retained X threshold predicts a constant everywhere for all three
modes, matching the reference. The training domain excludes discarded weights
and uses the representative X values after duplicate consolidation.

The interpolator binds its raise behavior during fit and when loading saved
state. Switching `out_of_bounds` to `"clip"` takes effect immediately for
`predict` and `transform`.

The solver uses O(n) time and storage; sorting and automatic ranking use
O(n log n), and prediction uses binary search in the retained thresholds.
These are algorithmic bounds, not measured performance claims.

## Public helpers

Both public helpers accept same-dtype Float32 or Float64 vectors as Lists or
one-dimensional NDArrays. Dense views are read in logical order. Pass the
same container type for every input of a helper.

`isotonic_regression(y, sample_weight=None, y_min=None, y_max=None,
increasing=True)` fits an **already ordered** target sequence. All options
are keyword-only. Supply weights as a borrowed vector, an Optional vector, or
`None`. Convert integral targets to Float32 or Float64 before calling the
helper. The helper follows SciPy's weight check and rejects values
less than or equal to zero. NaN and positive infinity participate in the
pooling arithmetic and can produce NaN results. Estimator fit and score
require finite caller-supplied weights. For a single target in an NDArray,
the helper also accepts a rank-zero NDArray weight of the same dtype. It
counts as one weight. The helper returns a new vector with the same length,
dtype and container type as y and preserves input order.

`check_increasing(x, y)` returns a Bool from Spearman's rank correlation.
Each dense input may independently have shape `(n,)` or `(n, 1)`. Each List
input is flat. Both inputs must have the same number of samples. Infinities
participate in ranking. Empty inputs, NaN values and constant inputs give
undefined correlation and return `False`. Direct calls write reference
warnings to standard error as `Category: message` lines, in occurrence order.
A constant vector with two or more entries triggers `ConstantInputWarning`.
For more than three pairs, a Fisher interval spanning zero or an undefined
correlation triggers `UserWarning`. Automatic fit records the same diagnostics
in `fit_warnings`.

`score` returns NaN for a valid single-sample query and writes
`UndefinedMetricWarning` to standard error in the same format. It validates
score weights before issuing the warning. Moxie uses standard error for these
direct-call diagnostics in place of Python warning filters.

## Composition

- `clone(model)` and `model.copy()` follow the estimator rules above.
- `IsotonicCVAdapter[dtype]` and `IsotonicScorer[dtype]` work with
  `moxie.model_selection` `cross_val_score`, `cross_validate` and
  `GridSearchCV` or `RandomizedSearchCV`. They use the estimator's NDArray
  input shapes by default. Set `list_inputs=True` for flat Lists, or
  `column_inputs=True` for one-column nested Lists. In both List modes, y
  and sample weights are flat Lists of the estimator dtype. Use the matching
  `Adapter.Scorer` type to construct an explicit scorer. After refit,
  `search.predict(X)` and `search.transform(X)` accept the adapter's input
  type and return a rank-one NDArray of the estimator dtype. For List
  results, call `predict(X)` or `transform(X)` on `search.best_estimator_()`.
- Configure `model.set_output(transform="table")` before constructing either
  search. After refit, `search.transform_output(X)` accepts the adapter's input
  type and returns the winner's selected array-or-table variant. The List
  adapters call the corresponding List overload on the winner. The standard
  `search.transform(X)` returns a rank-one array.
- `cross_val_predict[IsotonicCVAdapter[]](model, X, y, IsotonicCVAdapter())`
  returns one held-out prediction per sample in the original row order.
  It returns a rank-one NDArray of the estimator dtype for both dense
  and List inputs. Supply training weights with `fit_metadata`.
  Use the default five-fold split, a `KFold` object, or explicit
  `List[IndexSplit]` folds whose test indices partition the input.
- `moxie.calibration` uses `IsotonicRegression` internally for
  `method="isotonic"`.
- `make_pipeline(StandardScaler(), IsotonicRegression())` accepts
  one-column X and a one-dimensional target array. Instantiate both steps
  with Float32 to use a Float32 pipeline.

Pass optional per-row weights explicitly as `fit_metadata` and `score_metadata`.
Each weight vector must align with the original samples and use the same dtype
and container as y. Moxie checks the full weight vector before selecting rows
for each fold. Scikit-learn can pass a mismatched-length vector through
unchanged to each fold.
The default split is an unshuffled five-fold `KFold`. To supply other splits, pass
a `List[IndexSplit]` through model selection's `cv` argument.

Pass a regression scorer name such as `scoring="neg_mean_absolute_error"`
to `cross_val_score` or the `GridSearchCV` constructor. `cross_validate`
also accepts a list of names in result-column order. Omitted scoring and
explicit `"r2"` both use the estimator's same-dtype R². Other names use the
shared [regression scorers](../metrics/regression.md#model-selection) and
their accumulation and weight rules. With the List adapter, these scorers
convert fold-local inputs and optional weights to same-dtype NDArrays using
`numojo.array`. Pass score weights through `score_metadata`. In scikit-learn
an explicit scorer has its own sample-weight request.

```mojo
from moxie.isotonic import IsotonicCVAdapter, IsotonicRegression, IsotonicSearchValue
from moxie.model_selection import GridSearchCV, cross_val_score

comptime Adapter = IsotonicCVAdapter[]
var model = IsotonicRegression(out_of_bounds="clip")
var adapter = Adapter()
var scores = cross_val_score[Adapter](
    model, X, y, adapter, adapter.default_scorer(), adapter.default_cv(X, y), None, None,
)
var grid = Dict[String, List[IsotonicSearchValue]]()
grid["y_max"] = [IsotonicSearchValue(8.0), IsotonicSearchValue(NoneType())]
var search = GridSearchCV[Adapter](model, grid, adapter)
_ = search.fit(X, y)
var predictions = search.predict(X)
```

Grid values use `IsotonicSearchValue`. Bounds take Float64 or `NoneType()`
to clear a bound. Direction takes Bool or `String("auto")`. Out-of-bounds
mode takes a String.

### Sample-weight requests

`set_fit_request(sample_weight=...)` and `set_score_request(sample_weight=...)`
mutate the model fluently. Pass `True` to request the standard name, an ASCII
identifier to request an alias, `False` to decline weights, or `None` to reject
weights supplied to a parent under the standard name. Both methods default
to rejecting incoming weights until configured. Omitting the argument in a
setter preserves that method's existing request.

```mojo
_ = model.set_fit_request(sample_weight="training_weights").set_score_request(sample_weight=True)
var requests = model.get_metadata_routing()
var weight_name = requests.fit.requested_name()
```

`get_metadata_routing()` returns an independent snapshot and satisfies
`FitScoreMetadataRequestProvider` from `moxie.metadata_routing`. Generic
parents can query both requests before or after fit. Fitted copies and
unfitted clones preserve both requests. Direct `fit` and `score` always use
their explicit `sample_weight` arguments. Supervised Pipeline
[`fit`](../pipeline/sequential.md#fit-sample-weight-requests) and
[`score`](../pipeline/sequential.md#scoring) resolve named weights from
their typed `metadata` dictionaries. For a pipeline ending in isotonic
regression, pass its fit alias to `fit_transform`, `fit_transform_table`, or
`fit_transform_output` with the training target and the same `metadata`
dictionary. These methods return an NDArray, a native labeled table, or the
selected output variant, respectively.

An isotonic step can also request weights when used as an intermediate
supervised transformer. Set its fit request and pass that key in the
Pipeline's `metadata` dictionary. The Pipeline passes the training target to
the isotonic step, which fits with the resolved weights and forwards its
rank-one array of transformed training values. The next step must accept a
rank-one array. For example, two isotonic steps can request different aliases
and receive separate weight arrays. The prefix implements the shared
`FitTransformWeightRouter` contract.

For `cross_val_score` and single-scorer `cross_validate`, pass the named weight
dictionary as `metadata=`, the typed counterpart of scikit-learn's `params`.
Its values use the adapter's input dtype and container. Fit and score can
request the same key or their own aliases. The adapter rejects unused keys
and unset requests before fold evaluation. The scoring path checks and slices
the resolved vectors by row.
Use default folds, a materialized fold list, or a splitter. Splitter inputs
use the separate typed `groups` and `split_target` keywords.

```mojo
_ = model.set_fit_request(sample_weight="training_weights")
_ = model.set_score_request(sample_weight="scoring_weights")
var metadata = Dict[String, NDArray[DType.float64]]()
metadata["training_weights"] = training_weights.copy()
metadata["scoring_weights"] = scoring_weights.copy()
var scores = cross_val_score[Adapter](model, X, y, adapter, metadata=metadata)
var result = cross_validate[Adapter](
    model, X, y, adapter, metadata=metadata, return_train_score=True,
)
```

Omit `scoring` to use the estimator's score, or set `scoring=` to one scorer
name or typed `IsotonicScorer`. The `cross_validate` result uses the
metric name `"score"` and can also return training scores, fitted estimators
and fold indices. Training scores use the training rows of the score weights.

A scorer selected by string uses the registered metric with unweighted
scoring. Supply only keys requested by fit in `metadata` for that call.
An explicit `IsotonicScorer` can request its own weights. The resolver uses
the estimator's fit request and the scorer's score request. Without a scorer
request, the explicit scorer consumes no metadata. Set `sample_weight=None`
to reject a supplied standard weight key as unset, or use `True`, `False`, or
an alias as with the estimator setter.

```mojo
var scorer = Adapter.Scorer("neg_mean_absolute_error")
_ = scorer.set_score_request(sample_weight="scoring_weights")
var scores = cross_val_score[Adapter](
    model, X, y, adapter, scoring=scorer.copy(), metadata=metadata,
)
```

For multimetric `cross_validate`, pass the typed scorer list and its
ordered metric labels as two arguments. This is the native counterpart of
scikit-learn's dictionary of scorers. Each scorer can request a different
weight alias or share an alias with fit or another scorer. The result's score
arrays have candidate, fold and metric axes in that order.

```mojo
var r2 = Adapter.Scorer("r2")
_ = r2.set_score_request(sample_weight="training_weights")
var scorers: List[Adapter.Scorer] = [r2^, scorer.copy()]
var result = cross_validate[Adapter](
    model, X, y, adapter, scorers, ["r2", "mae"], metadata=metadata,
    return_train_score=True,
)
```

Use `scoring=List[String](["r2", "neg_mean_absolute_error"])` for registered
metrics with unweighted scores and supply fit weights in `metadata`. Both
forms accept default folds, materialized folds or a splitter. Splitter
arguments remain explicit.

For single-scorer `GridSearchCV` and `RandomizedSearchCV`, pass the same typed
dictionary to `search.fit(X, y, metadata=metadata)`. The default score uses the
estimator's score request. For an explicit scorer, pass
`scoring=List[Adapter.Scorer]([scorer^])` to the constructor. Search then reads
that scorer's request. A metric selected by string consumes no metadata, so
supply only the fit keys in that case. Both searches use the full fit vector
for refitting. Splitter inputs remain separate `groups` and `split_target`
arguments. To supply resolved weights directly, use the separate fit and score
arguments. `adapter.route_metadata` is available when the caller needs those
weights separately.

For multimetric search, pass the typed scorer list as `scoring=` and its
ordered labels as `metric_names=`. Use `refit=String("r2")` to select a
winning metric by its label, or `refit=False` to collect fold results without
refitting. Search slices each scorer's requested weights for train and test
folds independently. A list of registered scorer names selects unweighted
metrics and accepts the estimator's fit metadata.

After refit, pass weights for the evaluation data in
`search.score(X_eval, y_eval, metadata=score_metadata)`, where `score_metadata`
is a separate typed dictionary keyed by the score request. A default scorer
uses the estimator's score request and an explicit `IsotonicScorer` uses its
own request. A string-selected scorer accepts an empty dictionary and scores
without weights. For multimetric search, the named refit scorer is the sole
consumer and Moxie resolves its aliases to weights before scoring. The pinned
scikit-learn revision forwards multimetric aliases as keyword arguments to the
refit scorer, which can cause a metric to reject the alias. Keys requested
only by fit or another scorer are unexpected during scoring. Pass an
`Optional` weight vector to the same keyword to supply weights directly.

For `cross_val_predict`, pass the typed dictionary directly as
`metadata`, the native counterpart of scikit-learn's `params`. The adapter
resolves the fit request before fitting any folds and rejects keys used solely
by scoring. Both NDArray and List adapters support default folds, materialized
folds and explicit splitters.

```mojo
_ = model.set_fit_request(sample_weight="training_weights")
var prediction_metadata = Dict[String, NDArray[DType.float64]]()
prediction_metadata["training_weights"] = training_weights.copy()
var predicted = cross_val_predict[Adapter](
    model, X, y, adapter, metadata=prediction_metadata,
)
```

Use `fit_metadata` to pass weights directly without consulting requests.
`adapter.route_fit_metadata(model, metadata)` remains available when a caller
needs an owned resolved fit vector.

### Estimator tags

`get_tags(model)` from `moxie.base` returns a value snapshot with
`input_tags.one_d_array=True`, `input_tags.two_d_array=False`, and
`_skip_test=False`. Its target tags report a required, single-output target.
These reference values apply to both dtypes before and after fit. The
estimator also accepts an `(n, 1)` array as a single-feature input.

## Persistence

Use the experimental [native model format](../serialization.md) for fitted or
unfitted estimators. Select the schema with the same dtype as the model.

```mojo
from moxie.isotonic_serialization import IsotonicRegressionSchema
from moxie.serialization import load_model, save_model

comptime Schema = IsotonicRegressionSchema[]  # Float64
save_model[Schema](model, "isotonic.moxie")
var restored = load_model[Schema]("isotonic.moxie")
```

Use `IsotonicRegressionSchema[DType.float32]` for Float32. The schema stores
the current configuration separately from fitted state, including configuration
changed since the last fit. It restores independent threshold Lists without
refitting. Constructor values retain their normal fit-time validation.
Fit diagnostics describe the current instance's last successful fit.
They start empty after loading an archive.
Version 3 preserves the output mode and the fit and score sample-weight
requests for fitted and unfitted models. Versions 1 and 2 load with the
`"default"` output mode. Version 1 also loads with the default requests.
Fitted thresholds must be finite, with strictly ascending X, monotone y in
the fitted direction, and a domain matching the two endpoints.

Loading binds the interpolator's raise behavior to the saved configuration,
as scikit-learn does when unpickling. For example, if you fit with `"raise"`
and then set `out_of_bounds="nan"`, the loaded model returns NaN outside the
training domain.

## Scope and validation

Python bindings, automatic heterogeneous dtype coercion and pandas output
remain open.
For estimator fit and score, pass a weight vector in the same dtype and
container type as y.
`get_feature_names_out(input_features)` accepts and ignores the optional names,
as the reference does. Sparse inputs
are unavailable in this typed API; see [dense scope](scope.md). Errors use
Mojo `Error` with `ValueError`/`NotFittedError` prefixes. See the shared guide
for in-place fitting and typed configuration differences.

`pixi run python tools/isotonic_checks.py test` covers trait conformance,
validation, clone/copy ownership, repeat fits, 1-D and one-column equivalence,
strided arrays, direction, bounds, weighted R², and native persistence.
`pixi run python tools/isotonic_checks.py parity` compares deterministic
Float64 and Float32 cases, including cancellation in pooled blocks, Float32
R² underflow and overflow, extreme interpolation and scalar and multidimensional
`f_` queries in both dtypes, nonfinite and rank-zero helper weights,
overflow in tied weights,
both public helpers with Lists and NDArrays, default and labeled transform
output, scaler pipeline predictions, labeled tables and weighted scoring,
scoring dense column targets with and without weights directly and through a
scaler pipeline, interpolator reconstruction, validation edges, warning
diagnostics, named CV and grid-search weights, out-of-fold predictions,
and input tags against the pinned Python modules and Cython tie engine.
The scikit-learn support wheel and SciPy come from the locked Pixi environment.
Float64 uses `atol=rtol=2e-12` and Float32 uses `atol=rtol=2e-6` to allow for
differences in rounding and reduction order.
Threshold counts, X thresholds, domain, direction, and NaN locations must match. Fixture generation
and subprocess orchestration are test tooling only.

Reference sources: `../../../scikit-learn/sklearn/isotonic.py`,
`../../../scikit-learn/sklearn/_isotonic.pyx`,
`../../../scikit-learn/sklearn/tests/test_isotonic.py`, and the isotonic user guide.
The weighted least-squares PAVA formulation is also documented by
[SciPy](https://scipy.github.io/devdocs/reference/generated/scipy.optimize.isotonic_regression.html).
Local reference copies, mathematical citations, revisions, and licenses live
under ignored `docs/private/isotonic/`.

To reproduce the small native timing and memory baseline after parity:

```sh
pixi run python tools/isotonic_benchmark.py --processes 1 --values 3 --warmups 1 --loops 3 -o benchmarks/isotonic/baseline.json
```

The driver excludes process startup from timings and records whole-process peak
RSS separately. These short runs do not establish performance superiority.
