# FrozenEstimator

`from moxie.frozen import FrozenEstimator, FrozenParams, is_clusterer` provides
a pure Mojo wrapper around any `BaseEstimator & Deinitable`. `FrozenEstimatorAPI` remains
the family contract. Shared estimator contracts are unchanged.

```mojo
var model = DummyRegressor()  # mean-only implementation in examples/frozen/
model.fit(X, y)
var frozen = FrozenEstimator(model^)
frozen.fit(X, different_y)   # checks fitted state, never calls model.fit
var same_state = clone(frozen)
var predictions = same_state.predict(X)
print(frozen.estimator().constant_.value())
```

After `pixi run build`, run the complete example with
`builds/examples/frozen/frozen`.

## Ownership and fitted state

Construction consumes an estimator (`model^`). To retain an independent source
value, explicitly pass `model.copy()` when its copy semantics provide independent
state. The wrapper does not clone the incoming estimator: normal estimator
cloning would discard the fitted buffers.

The wrapper owns an `ArcPointer` internally. Its `estimator()` accessor returns
an immutable borrow. Wrapper copies, `clone(frozen)`, and `get_params()` records
share the same allocation and preserve fitted state, without calling the inner
clone implementation or copying its learned buffers. They remain valid after
the original wrapper goes out of scope. The last owner releases the allocation.
Underscore-prefixed storage is internal; public accessors do not permit mutation.
Explicit `partial_fit` calls do mutate the shared estimator, as described below.
As with other immutable borrows, this does not make an estimator's own internally
shared mutable buffers deeply immutable.

`set_params(estimator=new_model^)` replaces the estimator in that wrapper only.
Existing clones and saved parameter records keep the previous allocation.
Replacement must have the same concrete estimator type; construct a new wrapper
to change types. Both construction and replacement accept unfitted estimators;
subsequent `fit` then raises `NotFittedError`. Fitted-state queries delegate to
the current estimator, including for stateless estimators.

`fit` checks **only fitted state**, exactly as the reference does. It ignores
features and targets, including empty, inconsistent, or otherwise invalid data.
The supervised, unsupervised, and weighted-fit trait signatures are supported
when present on the wrapped estimator. A generic two-argument overload also
accepts ignored values outside its input and target types. No fit overload calls
the wrapped estimator or changes learned state.

## Parameters and capability forwarding

`get_params(deep=True)` and `get_params(False)` return the same typed
`FrozenParams[E]` shape, containing only the estimator ownership handle. Inspect
the estimator through `params.estimator()`. Restore it with
`frozen.set_params(params)` or construct another wrapper with
`FrozenEstimator[E](params)`. `set_params()` without arguments is a no-op.

Inner parameter records and `estimator__parameter` keyword updates are rejected
at compile time. Calling mutating methods through either read-only accessor is
also rejected. This is deliberately stricter than Python's mutable
`frozen.estimator` attribute.

| Wrapped capability | Forwarded methods and behavior |
| --- | --- |
| `Predictor` | `predict`, preserving the associated prediction type |
| `SupervisedScorer` | `score`, including optional sample weights |
| `UnsupervisedScorer`, `WeightedUnsupervisedScorer` | `score(X, y=None)` and, for weighted scorers, the keyword-only `sample_weight` overload |
| `ClassifierMixin`, `RegressorMixin` | Corresponding trait identity and scoring |
| `ClusterIdentity` | Cluster identity through `moxie.base.is_clusterer` |
| `ProbabilityPredictor`, `LogProbabilityPredictor` | `predict_proba`, `predict_log_proba` |
| `DecisionFunction` | `decision_function` |
| `TransformerMixin`, `InverseTransformer` | `transform`, `inverse_transform` |
| `LabeledTransform` | `transform_table(X)` returns the child's labeled result |
| `TransformOutputProvider` | `transform_output(X)` uses the child's selected container |
| `SampleScorer`, `DensityMixin` | `score_samples`, estimator-specific density `score` |
| `OutlierMixin` | Corresponding trait identity and inference methods |
| `FeatureNamesOut` (`moxie._feature_metadata`) | `get_feature_names_out(input_features=None)`, so `Pipeline.get_feature_names_out` works through a frozen step |
| `InputFeatureCount` | `get_n_features_in()`, the native counterpart of delegated `n_features_in_` |
| `FeatureImportancesProvider` | `get_feature_importances()` returns the child's owned importances in input feature order and raises if the child is unfitted |
| `EstimatorTagsProvider` | `get_tags(frozen)` from `moxie.base` returns the child's native tags with `_skip_test=True` |
| `PairwiseInput` | `pairwise_input(frozen)` from `moxie.multiclass` reports the child's current pairwise input configuration |
| `FitMetadataRequestProvider` | `get_metadata_routing()` returns the child's fit-only sample-weight request |
| `FitScoreMetadataRequestProvider` | `get_metadata_routing()` returns the child's fit and score sample-weight requests |
| `ScoreMetadataRequestProvider` | `get_score_request()` returns the child's independent score sample-weight request |
| `WeightedUnsupervisedEstimator` | `fit(X, sample_weight=...)` checks fitted state |
| `PartialFitMetadataRequestProvider`, `PartialFitClassesRequestProvider` | `get_partial_fit_request()` and `get_partial_fit_classes_request()` return the child's incremental requests |
| `TransformCopyRequestProvider` | `get_transform_request()` and `transform(X, copy=...)` forward the child's copy request and transform overload |
| `MutableTransformCopyRequestProvider` | The same request getter and a keyword-only `transform(X, copy=...)` overload that borrows `X` mutably |
| `InverseTransformCopyRequestProvider` | `get_inverse_transform_request()` and `inverse_transform(X, copy=...)` forward the child's inverse transform request and overload |
| `PredictCopyRequestProvider` | `get_predict_request()` and `predict(X, copy=...)` forward the child's copy request and prediction overload |

Wrapped `Pipeline` and `FeatureUnion` instances expose the first child's input
width through `get_n_features_in()`. The query uses the child's learned state.
`tests/frozen/compare_composition_width.py` compares both widths exactly against
a build of the pinned scikit-learn revision after frozen fit and clone.

Each capability is conditional on the wrapped type's trait conformance. Missing
capabilities fail compilation, and configuration-dependent errors from supported
methods propagate unchanged. Associated result types, shapes, and dtypes are
preserved. There are no conversions or numerical kernels in the wrapper.

`fit_predict` and `fit_transform` are not exposed.

For labeled or runtime-selected output, configure and fit the child before
transferring it into `FrozenEstimator`. The wrapper exposes the shared
inference traits through an immutable borrow of the child. These traits also
work through nested frozen wrappers and as the final step of a `Pipeline`
or `TransformerPipeline`. Training output and output configuration require
the corresponding capabilities on a mutable estimator.

`transform_table(X, copy=...)` and `transform_output(X, copy=...)` use the
child's corresponding copy overload when it implements that capability.
Resolve an alias with `frozen.get_transform_request().route(metadata)` for a
direct call or pass `metadata` to the pipeline's inference method.
StandardScaler preserves its borrowed input for both flags.
PLSRegression uses a mutable input borrow for explicit copy flags and can
center the input in place for `copy=False`. As a final pipeline step it
receives the preceding transform's result. The parity test compares native
labeled tables with scikit-learn's pandas output after cloning and nesting.

When freezing a fitted `Pipeline` or `TransformerPipeline`, pass the steps'
copy aliases as `metadata` to `transform`, `transform_table`, or
`transform_output`. These methods borrow and preserve `X`. The corresponding
`transform_inplace`, `transform_table_inplace`, and `transform_output_inplace`
methods accept the same metadata with a mutable borrow of `X`. A first step
that supports mutation can then modify `X` when it receives `copy=False`.
Pass the dictionary to the outermost call when using nested frozen wrappers
or composing a frozen pipeline as a step. In scikit-learn, a single
`transform(X, **params)` call selects the configured output container and
permits a step to mutate `X` when it receives `copy=False`.

### Dense cross-validation and search

Use the built-in [dense supervised adapter](../../families/model_selection/algorithms/search/docs/search.md)
with a frozen classifier or a frozen classifier pipeline. For a fitted Float64
LDA with `List[Int]` targets:

```mojo
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.frozen import FrozenEstimator
from moxie.model_selection import DenseSupervisedAdapter, GridSearchCV, cross_val_score

comptime Classifier = LinearDiscriminantAnalysis[DType.float64, Int]
comptime Adapter = DenseSupervisedAdapter[FrozenEstimator[Classifier], List[Int]]
var frozen = FrozenEstimator(fitted_lda^)
var scores = cross_val_score[Adapter](frozen, X, y, Adapter())
var grid = GridSearchCV[Adapter](frozen, Dict[String, List[Float64]](), Adapter())
_ = grid.fit(X, y)
```

The adapter selects five unshuffled stratified folds by default for binary and
multiclass classifiers. Pass `cv=` with a `List[IndexSplit]` to supply folds.
Each fold scores the originally fitted estimator through a frozen clone. An
empty grid evaluates that configuration once. The same adapter works with
`RandomizedSearchCV`. Nonempty parameter spaces need a typed parameter applier,
and the frozen wrapper accepts only same-type estimator replacement.

At the pinned scikit-learn revision, both search classes assign the result of
`FrozenEstimator.set_params`, which returns `None` and causes an
`AttributeError` before scoring. Native search preserves the fitted estimator
through fold evaluation and refit. `tests/frozen/compare_cv_search.py` checks
that reference error and compares native search scores with the mean of pinned
`cross_val_score` outputs and refit predictions with the pinned frozen model.

### Incremental fitting

Like the pinned Python implementation, freezing disables `fit` but does **not**
disable `partial_fit`. Wrapping an `IncrementalRegressor`, `IncrementalClassifier`,
or `IncrementalTransformer` conditionally preserves that trait and forwards its
`partial_fit` signature. Classifier `classes` defaults to `None`; transformer
`y` defaults to `None`. The wrapped method performs all validation, can initialize
an unfitted estimator, and propagates errors unchanged. There is no wrapper
fitted-state precheck, no no-op substitute, and no rollback of inner mutations.

Updates are visible through existing copies, clones, saved parameter records,
and nested wrappers sharing the same estimator allocation. `fit` remains a no-op
after an update. Replacing an estimator still changes only that wrapper's handle.
Accessors return immutable borrows, but the allocation is no longer assumed to
remain unchanged across calls to `partial_fit`. Do not retain interior views
across updates through another shared handle or perform concurrent reads and
updates; reference counting does not synchronize estimator operations.

These overloads return a mutable borrow of this wrapper, following the shared
fluent contract. A child implementing `WeightedIncrementalRegressor` accepts
`partial_fit(X, y, sample_weight=...)`. A child implementing
`WeightedIncrementalClassifier` also accepts optional `classes`. The update
weight uses the child's `PartialFitWeight` type. Nonincremental estimators
reject `partial_fit` at compile time.

### Cluster identity

Use `from moxie.base import is_clusterer` and `is_clusterer(model)` for native
cluster identity. The query checks the `ClusterIdentity` trait, which ordinary
clusterers inherit through `ClusterMixin`. Frozen wrappers preserve that
identity through clones and nesting, including before fit. The original
`moxie.frozen.is_clusterer` import remains available.

The identity trait works independently of `fit_predict` and `predict`.
Freezing removes the training-label capability and continues to forward
`predict` when the child supports it.

### Estimator tags

When the child implements [`EstimatorTagsProvider`](../interfaces.md#estimator-tags),
`get_tags(frozen)` works before and after fit, through clones and nested
wrappers. The snapshot preserves the child's input-rank flags and sets
`_skip_test=True` for the wrapper. Editing the snapshot leaves the child and
subsequent queries unchanged. Wrapping an estimator without the optional tag
trait leaves the tag query unavailable at compile time.

Pairwise input is tracked by a separate trait. For example,
`pairwise_input(FrozenEstimator(SVC(kernel="precomputed")))` is true even
before fit. Replacing the child changes the query for that wrapper, and
previous clones still reference the prior child. The consumer remains
responsible for choosing the appropriate matrix slices from that query.

### Metadata requests

Configure the estimator's fit and score requests before transferring it to
`FrozenEstimator(model^)`. If the child implements
[`FitScoreMetadataRequestProvider`](../interfaces.md#sample-weight-requests),
`frozen.get_metadata_routing()` returns its independent request snapshot.
The query works before fit and through clones and nested wrappers. A caller
can resolve each method's request with `route(metadata)` and pass the resolved
`sample_weight` by keyword. Weighted fit checks fitted state and ignores the
weight. Score forwards the resolved weight to the child.

For a fit-only provider such as StandardScaler, `get_metadata_routing()`
returns a single `SampleWeightRequest`. Call `route(metadata)` directly on
that owned snapshot. The getter works before fitting and through clones and
nested wrappers.

For a frozen StandardScaler prefix, configure
`scaler.set_fit_request(sample_weight="scaler_fit_weights")` before wrapping.
Pass a `Dict[String, NDArray[dtype]]` keyed by that alias to
`pipe.fit(X, y, metadata=...)`. The pipeline calls the frozen wrapper's
weighted `fit`, which checks fitted state and ignores the weight, then
transforms with the existing scaler statistics. The same routing works with
`pipe.fit_transform(X, y, metadata=...)` when the final step supports it.

The combined snapshot has fixed fit and score fields. Each unconfigured request
is unset. The Python wrapper initially reports an empty routing record until
its child stores explicit requests. Native request setters are called on the
child before wrapping, since the wrapper exposes the child by immutable borrow.

For a fitted clusterer such as `KMeans`, set
`model.set_score_request(sample_weight="validation_weight")` before wrapping
it. Use `frozen.score(X, sample_weight=weights)` for direct scoring. A pipeline
ending in the frozen clusterer accepts
`pipe.score(X, metadata={"validation_weight": weights})`. The pipeline resolves
the alias through `get_score_request()`, and the wrapper forwards the resolved
weights to the fitted clusterer. Both the request and weighted scoring work
through clones and nested frozen wrappers.

For incremental classifiers such as `GaussianNB`, configure
`model.set_partial_fit_request(classes="batch_classes", sample_weight="batch_weights")`
before freezing. Resolve the aliases from typed dictionaries with the two
incremental request snapshots and pass the resolved arguments to `partial_fit`.
The requests are available before fit and through clones and nested wrappers.

For a frozen `StandardScaler` prefix, configure
`scaler.set_transform_request(copy="scaler_copy")` before wrapping it.
A supervised pipeline can then route the Boolean alias through
`pipe.predict(X, metadata={"scaler_copy": False})` and its other
[supported inference methods](../pipeline/sequential.md). The same alias
works in `pipe.fit(X, y, metadata=...)` for a frozen prefix and in
`pipe.fit_transform(X, y, metadata=...)` for a frozen prefix or a compatible
frozen final step. Optional-target pipelines route the alias through
`fit(X, metadata=...)` and `fit_transform(X, metadata=...)` as well.
The request is available through clones and nested frozen wrappers. The scaler
retains its borrowed-input contract and preserves the caller's data.

For `PLSRegression`, `PLSCanonical` and `CCA`, set the child's transform
request before freezing. Resolve the request with
`frozen.get_transform_request().route(metadata)` and pass the optional Boolean
to `frozen.transform(X, copy=...)`. This keyword overload requires mutable
`X`. An explicit `False` normalizes `X` in place, while `True` or an absent
key preserves it. Use `transform(X)` with immutable inputs. The request
and overload are available through clones and nested wrappers. The two copy
providers are selected by the child's trait. The borrowed provider takes
precedence because Mojo treats its overload as a candidate for both traits.
In a sequential pipeline, `transform(X, metadata=...)` can route this request
to a frozen step that receives an intermediate from a preceding transform.
For example, `pipe.transform(X, metadata={"projection_copy": False})` lets a
frozen PLS step normalize the array produced by an earlier StandardScaler.
The same routing applies to `predict(X, metadata=...)`, classifier inference,
and `score(X, y, copy_metadata=...)`. When a frozen PLS step is first, the
pipeline gives it an independent copy of the borrowed input if the caller
supplies its requested flag. The caller's array is preserved even with
`copy=False`.

A frozen pipeline exposes the same scoring overloads as its wrapped
pipeline. Supply Boolean transform flags through `copy_metadata` and score
weight aliases through `metadata`. With transform flags alone, callers can
also pass explicit `sample_weight` when the final estimator supports weights.
A parent pipeline can route both dictionaries through a frozen final
pipeline, including through multiple frozen wrappers. It validates the
requested aliases before running the transforms. The pinned sklearn parent
rejects aliases for stages inside a frozen child pipeline. The parity tests
compare Moxie's combined call with separately routed reference stages.
The [supervised scoring comparison](../../tests/pipeline/nested_copy_inference_parity.py)
and [optional-target scoring comparison](../../tests/pipeline/cluster_score_parity.py)
exercise both Float32 and Float64.

A dense `FeatureUnion` can route transform copy aliases to frozen branches
through `fit_transform(X, metadata=...)` and `transform(X, metadata=...)`.
Each mutable-only branch that receives a flag gets its own workspace, so
sibling branches see the original values.
See [FeatureUnion copy routing](../pipeline/feature-union.md#route-transform-copy-requests).

Configure `scaler.set_inverse_transform_request(copy="inverse_copy")` before
freezing to request copy metadata independently for the inverse method. Pass
`pipe.inverse_transform(Z, metadata={"inverse_copy": False})` in a
[transformer pipeline](../pipeline/sequential.md#transformer-only-pipelines),
or resolve the alias with `frozen.get_inverse_transform_request().route(metadata)`
and pass that optional Boolean to `frozen.inverse_transform(Z, copy=...)`.
Clones and nested frozen wrappers expose the same request. When the frozen
estimator wraps an inverse-capable transformer pipeline, pass the alias
dictionary to `frozen.inverse_transform(Z, metadata=...)`. A parent
transformer pipeline accepts aliases from a frozen child pipeline alongside
its own aliases, validates them together, and applies the inverse transforms
in reverse step order. The pinned sklearn wrapper accepts the aliases
directly and its parent pipeline rejects aliases from inside the wrapper.
The native StandardScaler borrows `Z` immutably and returns an owned array
for either flag value. In sklearn, `copy=False` may modify `Z` in place.

For a fitted `PLSRegression`, `PLSCanonical` or `CCA`, configure the
prediction request on the child before freezing. Resolve the alias from a
typed dictionary and pass the result to the keyword overload:

```mojo
_ = model.set_predict_request(copy="predict_copy")
var frozen = FrozenEstimator(model^)
var metadata: Dict[String, Bool] = {"predict_copy": False}
var copy = frozen.get_predict_request().route(metadata)
var predictions = frozen.predict(X, copy=copy)
```

With a frozen predictor as the final step, pass the request to
`pipe.predict(X, metadata=...)`. The pipeline resolves the final predictor's
copy alias along with any prefix transform aliases. This also works when the
final predictor sits inside a nested supervised pipeline. A frozen wrapper
around a fitted `Pipeline` or predictive `TransformerPipeline` accepts the
same `predict(X, metadata=...)` call as the wrapped pipeline. If that wrapper
is itself a final step, the outer pipeline validates its own aliases and
the aliases of the wrapped pipeline together before running any transforms.
The pinned sklearn wrapper accepts these aliases in a direct call, but its
parent pipeline rejects the wrapped pipeline's aliases.
The native pipeline call borrows the caller's input and allows in-place
operations on owned intermediates. In sklearn, a first step that receives
`copy=False` can modify the caller's input.

Frozen pipelines also accept the Boolean dictionary on `predict_proba`,
`predict_log_proba`, and `decision_function` when the wrapped pipeline
supports the corresponding method. These calls route transform aliases
through the prefixes of both pipelines when the frozen pipeline is a final
step. The same validation and input ownership rules apply. The pinned
scikit-learn parent pipeline rejects aliases requested inside a frozen final
pipeline for these methods as well.

The direct `predict(X, copy=...)` overload takes mutable `X`. `False` centers
it in place, and `True` or an absent key preserves it. The snapshot and
overload are available through clones and nested wrappers. Call `predict(X)`
for immutable inputs.

Broader automatic routing and arbitrary per-method metadata remain open
in the shared routing and composition contracts.

### Access to pipeline steps

For a wrapped `Pipeline` or `TransformerPipeline`, use `frozen.step[0]()`
for the prefix and `frozen.step[1]()` for the final step. Negative indices
`-2` and `-1` select the same steps from the end. Mojo resolves the index at
compile time because the two steps can have different types. Invalid indices
and calls on wrappers without the pipeline step capability fail compilation.
`len(frozen)` counts the two immediate steps of a wrapped sequential pipeline.

The result is an immutable borrow of the actual child, including its learned
state. Access also works before fitting, and the child still applies its own
fitted-state checks. Clones and nested frozen wrappers access the same child
allocation. See the pipeline contract for [sequential composition](../pipeline/sequential.md).
`tests/frozen/compare_composition_width.py` compares indexed step inference
with the pinned sklearn reference.

For a name supplied at run time, specify the expected concrete type, for
example `frozen.named_step[StandardScaler[]]("standardscaler")` for a
Float64 scaler. This returns the same immutable borrow as positional access
and works when both children have the same type. A missing name raises a
`KeyError`. A known name with a mismatched type raises a `TypeError`.
Lookup itself works before fit, just like positional access.

`frozen.named_steps()` borrows the wrapper and exposes the same typed lookup,
ordered keys, and membership checks as [a sequential pipeline](../pipeline/sequential.md).
Keep the wrapper alive while using the view.

### Slicing a frozen pipeline

Use `frozen.slice[stop=1]()` for the prefix, `frozen.slice[-1]()` for
the final step, or `frozen.slice[]()` for the whole pipeline. The half-open
bounds use Python's negative indexing and clipping rules. The bounds and
optional stride are compile-time parameters. Strides other than 1 fail at
compile time.

`FrozenPipelineSlice` shares ownership of the wrapped pipeline. It supports `len`,
slice-relative `step[index]()`, and `named_step[Step](name)` with the original
names. A slice shares the fitted children with its source, including through
clones and nested frozen wrappers. A slice remains usable after the source
wrapper goes out of scope or is assigned a different estimator. Slice access
is read-only in Mojo. sklearn returns a mutable Pipeline that shares its children.

Nonempty slices expose `transform`, `predict`, and `predict_proba` when the
selected estimator supports the operation. Use `slice.estimator()` to borrow
that estimator for other read-only methods. A final-step slice takes the
final step's input, such as the transformed data from the prefix slice.
An empty slice has length zero and reports itself fitted, like sklearn.

### Access to column transformers

Use `frozen.named_transformers_[StandardScaler[]]("scale")` to retrieve a
named estimator from a fitted `ColumnTransformer`, through clones and nested
wrappers as well. The same method accepts `"remainder"` if the fitted
composition recorded a remainder estimator. An empty column selection returns
the stored unfitted child.

The concrete type is required at compile time. The result follows
[Compose's typed lookup contract](../compose/columns/api.md) and returns a
copy. Looking up a child before fitting raises `NotFittedError`. A missing
name or mismatched type raises `KeyError`. Use
`frozen.estimator().transformers_()` to inspect records for symbolic
`"drop"` and `"passthrough"` entries. The focused comparison in
`tests/frozen/compare_composition_width.py` also checks column lookup.

## Native differences and scope

- Python clone returns the same wrapper object. Mojo clone returns a value
  sharing its estimator allocation; replacing one wrapper's estimator leaves
  other wrapper values unchanged.
- Learned attributes and custom read-only methods use `frozen.estimator()`;
  arbitrary attribute forwarding and inference overloads outside the shared
  traits are not synthesized.
- Fit, partial fit, and parameter changes return a mutable borrow of this wrapper.
  Nested parameter rejection occurs at compile time rather than as a Python
  `ValueError`.
- Arbitrary fit `*args`/`**kwargs`, dynamic metadata routing, tags outside
  the shared native record, bindings, and serialization remain outside the
  native interface. Classification and regression identity use Mojo traits.

The example's real `DummyRegressor` implements only unweighted mean fitting and
R2 scoring for single-output finite Float64 targets. Features are a
`List[Float64]` representing one feature; values are ignored, as in the reference.
Its learned `constant_` is an optional scalar, not a `(1, 1)` array. It supports
empty prediction inputs; alternative strategies and score weights raise clear
errors. It is example support, not an implementation of the whole dummy family
or a new export from `moxie.dummy`.

## Verification and reference

The reference is local scikit-learn `1.10.dev0`, revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`, especially
`sklearn/frozen/_frozen.py`, `sklearn/frozen/tests/test_frozen.py`, and
`sklearn/dummy.py`. The source is BSD-3-Clause; this wrapper implements its
behavior using native ownership and traits.

```sh
pixi install --locked
pixi run build
pixi run test
pixi run parity
builds/examples/frozen/frozen
```

To check only this family against the current Moxie sources, run
`pixi run python tools/frozen_checks.py all` or select `build`, `test`, or
`parity`. The build step refreshes the assembly and builds the frozen tests
and example. For `all` and `parity`, point `PYTHONPATH` at a source build of
the pinned scikit-learn checkout so its compiled extensions and Python source
match the reference. The parity step includes composition width and lookup,
dense CV and search, and fixed-threshold comparisons.

The native suite checks shared contracts, unfitted errors, repeated fitting,
clone lifetime and shared allocation, parameter replacement and restoration,
nested wrappers, conditional traits, successful forwarding, and error propagation.
Negative compilation checks cover unavailable methods (including `partial_fit`
on nonincremental estimators), nested parameters, and mutation through the public
accessors. Focused stateful probes cover all three incremental signatures,
shared updates, nested wrappers, delegated errors, and cluster identity.
Synthetic capability probes test dispatch only; the mean-regressor example supplies real learned predictions.

For reproducible reference comparisons, place the pinned scikit-learn checkout
at `../scikit-learn` (or pass `--sklearn-root PATH`), then run:

```sh
pixi run parity
```

The runner loads the **pinned local FrozenEstimator and DummyRegressor source
files**; installed sklearn supplies their supporting infrastructure. It reports
the support package versions and verifies the local Git revision. Forty
learned-model observations cover prediction, empty prediction, repeated fit,
cloning, R2, and estimator replacement/restoration across five target
distributions. Eleven additional synthetic observations compare probability,
decision, transformation and density dispatch. Prediction
fixtures are exactly representable and require exact equality; R2 allows
`rtol=atol=1e-12` for Float64 reduction-order differences. Python and its numerical
dependencies execute only this comparison tooling. This evidence establishes the
documented native scope, not full Python API parity.

The focused incremental, identity, tag and inspection comparison checks
synthetic stateful probes, SVC pairwise configuration and decision tree
feature importances. It loads both `_frozen.py` and `base.py` from the pinned
checkout, verifies the supporting Python sources and compares 24 observations
exactly. Run it from this project with a reference Python environment.

```sh
pixi run python tests/frozen/compare_frozen_updates.py --sklearn-root ../scikit-learn
pixi run python tests/frozen/compare_metadata_routing.py --sklearn-root ../scikit-learn
```

The metadata comparison checks the fit-only scaler alias and resolved weights,
predictions and scaled values after routing weights to a frozen scaler prefix,
both isotonic weight aliases, a frozen prediction after weighted fit,
the score using the resolved score weight, and the transform
alias and predictions of a pipeline with a frozen scaler prefix. It also checks
the inverse alias and recovered values with a frozen scaler and with direct
and nested frozen transformer pipelines. The nested comparison calls the
sklearn stages separately after checking the parent pipeline's rejection.
The fixtures use exactly representable values. The frozen PLS checks compare
the predict alias, input centering with `copy=False`, input preservation with `copy=True`, and
predictions, including calls to the frozen predictor through direct and nested
pipelines. The prediction tolerance is `rtol=atol=1e-12` for multiplication
rounding. The incremental comparison checks both aliases,
class ordering, class counts after two weighted updates, and predictions from
the shared frozen GaussianNB. Moxie's parity task includes these comparisons.

## Upstream test coverage

| Reference contract | Native evidence |
| --- | --- |
| `test_frozen_methods` | `test_frozen_capabilities.mojo` checks trait identity, inference dispatch and delegated errors; `compare_reference.py` compares learned predictions and scores |
| `test_composite_fit` | Fourteen negative compilation checks include rejection of `fit_predict` and `fit_transform` |
| `test_clone_frozen`, `test_check_is_fitted` | `test_frozen.mojo` covers shared allocation, clone lifetime, unfitted errors and repeated no-op fit |
| `test_frozen_params` | Typed parameter records, restoration, same-type replacement, and compile-time rejection of nested updates |
| `test_frozen_tags` | Native input tags and wrapper-only `_skip_test` in `test_frozen_updates.mojo`, plus trait identity in capability and cluster probes |
| `test_frozen_metadata_routing` | `test_frozen_metadata.mojo` and `compare_metadata_routing.py` cover fit and score weights, incremental weights and classes, transform copy through a pipeline, and predict copy with frozen PLSRegression |

`test_frozen_composition.mojo` wraps production estimators: a fitted
`LinearDiscriminantAnalysis` (no-op fit on different data, delegated
probabilities, decisions, transform and score, fitted clone) and a fitted
`StandardScaler` as the frozen prefix or with a frozen final classifier inside
`moxie.pipeline.Pipeline`, including pipeline clone, feature-name forwarding,
frozen branches in `FeatureUnion` and `ColumnTransformer` (training statistics
and `frozen__name` feature names, as in sklearn),
cross-validation and search with the built-in dense adapter, and Float32
transforms. The notebook
`notebooks/frozen/plot_frozen_examples.ipynb` compares a frozen dense
`LogisticRegression`, its predictions at a cutoff of 0.9 through
`FixedThresholdClassifier`, calibration of its fitted state through
`moxie.calibration.adapt_classifier(frozen.copy())`, and a pipeline with a
frozen `StandardScaler` followed by logistic regression. Run it with
`pixi run -e notebooks notebooks notebooks/frozen/plot_frozen_examples.ipynb`.

Capability probes establish forwarding contracts, not numerical coverage of every
wrapped estimator. Python object identity, arbitrary attribute forwarding,
cross-type replacement and dynamic arguments retain the differences listed above.
The integrated implementation comes from `moxie-frozen` commit
`ee63d6cd8093e3d1611bd0d3427359ad1fd58b98`; its original sibling checkout is not
a build or test dependency.
