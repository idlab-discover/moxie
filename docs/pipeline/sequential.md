# Typed sequential pipelines

`moxie.pipeline.Pipeline` now executes a transformer followed by a supervised
predictor in pure Mojo. It accepts existing foundation capability traits without
an estimator-specific adapter or `CompositionStep` conformance. Components move
into the pipeline; their parameters and learned state remain owned by them.

```mojo
from moxie.pipeline import Pipeline
from moxie.base import clone

# transformer and model are concrete estimators supplied by their families.
var pipe = Pipeline(transformer^, model^,
                    transformer_name="prepare", estimator_name="model")
pipe.fit(X, y)
var prediction = pipe.predict(X_test)
var fresh = clone(pipe)  # child clone hooks, no copied learned state
var params = fresh.get_params()
params.estimator = model_params
fresh.set_params(params)
```

The prefix must implement `TransformerMixin`. It also needs `FitTransformer`,
`SupervisedEstimator`, or `UnsupervisedEstimator` unless it is a
`FrozenEstimator`. The pipeline prefers `fit_transform` when available.
Ordinary prefixes without it are fitted and then transformed.
The final estimator implements `SupervisedEstimator` and `Predictor`.
Intermediate output and successor input types must match exactly. When an
unsupervised prefix (`UnsupervisedEstimator`, optional target) declares a
different target type than the final estimator, as `StandardScaler`
(`NDArray`) before `SVC` (`List[Label]`) does, the prefix is fitted with
`y=None`. sklearn passes `y` to such steps and they ignore it, so results are
identical; a prefix that actually needs `y` raises its own missing-target error.
A `FrozenEstimator` prefix checks that its wrapped estimator is fitted and
projects the training input without using the target passed to the pipeline.
Other supervised prefixes must match the final estimator's target type at
compile time. Targets must be copyable and destructible. Intermediate results and
constructor parameter records must be destructible. Optional-target foundation
methods currently require an owned target copy; no implicit dtype conversion
occurs. Inputs are borrowed and intermediate results live until the next method
returns. The engine introduces no numerical operations or array implementation.

Longer sequences use nested pipelines:

```mojo
var tail = Pipeline(second_transformer^, model^)
var pipe = Pipeline(first_transformer^, tail^)
```

This is nested sklearn Pipeline composition, not a flattened heterogeneous list.
Names are unique within each container. Names, child instances, and typed child
parameters are available as `transformer_name`, `estimator_name`, `transformer`,
and `estimator`. Assigning a same-type child replaces that instance, preserving
its state; changing a static type requires constructing a new pipeline.

## Passthrough steps

Use `Passthrough[Input]()` in place of sklearn's `"passthrough"` or `None`.
Its static type identifies the data representation. For example, a Float64
pipeline can skip preprocessing or end with a transform-only identity:

```mojo
from moxie.dummy import DummyRegressor
from moxie.pipeline import Passthrough, make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArray

comptime Identity = Passthrough[NDArray[DType.float64]]
var predictor = make_pipeline(Identity(), DummyRegressor())
var transformer = make_pipeline(StandardScaler(), Identity())
```

The step has no learned state. A terminal passthrough delegates the fitted
query to the prefix. An all-passthrough pipeline is always fitted. The step
returns a copy when called with borrowed data, so dense identity outputs can
be mutated independently of their inputs. When a terminal passthrough receives
an owned prefix result from `transform` or `fit_transform`, the pipeline
returns that result directly. The optional target type defaults to the input
type. Set `Passthrough[Input, Target]()` at the tail to retain a prefix's
different optional target type.

Passthrough keeps its position in step access and slicing. Feature-name lookup
forwards names across passthrough steps. A pipeline made entirely of passthrough
steps needs explicit input names because the typed method returns a
`List[String]`. sklearn returns `None` if those names are omitted.
`n_features_in_()` raises if the first step is passthrough, as in sklearn.

The [passthrough parity check](../../tests/pipeline/passthrough_parity.py)
compares dense Float32 and Float64 predictions, transforms, inverse transforms,
refits, and feature names exactly against the pinned scikit-learn checkout.

## Step access

`len(pipe)` counts the two immediate steps, including in a nested pipeline.
Use `pipe.step[0]()` or `pipe.step[-2]()` for the prefix and
`pipe.step[1]()` or `pipe.step[-1]()` for the final estimator. The index
is a compile-time parameter because it determines the return type.
An out-of-range index fails compilation.

For a name known at run time, use
`pipe.named_step[StandardScaler[]]("standardscaler")` with the expected
concrete child type. An unknown name raises a KeyError-style error and a
known name with the wrong type raises a TypeError-style error. Both accessors
borrow the stored child immutably, before or after fitting. The public child
fields support mutation. `FrozenEstimator` follows the same
[access contract](../frozen/api.md#access-to-pipeline-steps).

`pipe.named_steps()` returns a read-only view of the immediate steps. Use
`view.keys()` for an owned list of names in step order, `name in view` for
membership, and `view.get[StepType](name)` to borrow a child. The explicit
type replaces Python's heterogeneous Bunch values and attribute lookup.
The pipeline must outlive the view. The view reads the current names and child
state on each call, so it observes renaming and refitting of the source. As
with sklearn, if direct field edits introduce a duplicate name, lookup returns
the last matching step. Frozen pipelines expose the same view.

The [step parity check](../../tests/pipeline/steps_parity.py) compares
name order, step selection, lengths, slices and fitted outputs with pinned
scikit-learn.

Use `pipe.slice[stop=-1]()` for the prefix, `pipe.slice[-1]()` for the final
step, and `pipe.slice[]()` for both. Bounds are compile-time, half-open and
clipped like Python slice bounds. Only stride 1 is accepted. Slices count
immediate steps, so a nested pipeline remains one step at its parent level.

A slice borrows its source and provides read-only access to the selected fitted
steps. Its `step` and `named_step` accessors work within the selected range.
Nonempty slices forward `transform`, `predict`, `predict_proba`,
`predict_log_proba`, `decision_function`, `score_samples` and
`get_feature_names_out` when the selected estimator supports them.
Use `view.has_predict_proba()` to query whether `predict_proba` is enabled.
This is the Mojo equivalent of `hasattr(view, "predict_proba")` in sklearn.
It reads the selected final step's current configuration, including changes
made through the source pipeline. Empty slices and slices ending in a step
without probability prediction return `False`. The query takes no rows and
can run before fit. A `True` result describes the configuration. Inference
still requires fitted state and any probability parameters learned during fit.
The log-probability, decision and per-sample score methods take only `X`
and return the selected estimator's result with its original type and shape.
Use `view.classes_()` or `view.get_classes()` when the last selected step
provides ordered classifier labels. Both methods return an owned copy in that
classifier's target type and order, including after a source refit. They take no
input rows. Mojo exposes the labels as methods because availability and return
type depend on the selected step, while sklearn uses the `classes_` property.
An unfitted LogisticRegression terminal raises `NotFittedError` in Mojo.
Use `view.inverse_transform(X)` when the selected estimator implements
`InverseTransformer`. Pass data in the last selected step's output space.
The slice applies the inverse transforms in reverse order and returns data
in the first selected step's input space. The slice method takes only `X`.
Both immediate and flat slices expose `score` when their last selected step
supports aggregate scoring. A supervised scorer takes `score(X, y)` and an
optional `sample_weight`. An unsupervised scorer takes `score(X, y=None)`.
Weighted unsupervised scorers also accept the keyword `sample_weight`.
The slice transforms through the preceding selected steps and forwards the
arguments to its scorer. For routed scoring metadata, call the owning
pipeline's `score` method.
`view.estimator()` borrows that estimator for other read-only capabilities.
An empty slice has length zero and reports fitted, with no inference methods.
The source must outlive use of its slice. The view observes a later fit on the
source, and its step accessors borrow children immutably. In sklearn, a slice
can also mutate the shared children directly.

`PipelineParams` holds both names and both child parameter records. `deep` is
forwarded to each child; the native record shape is unchanged for `deep=False`.
Name validation precedes all parameter updates. Child updates run in order and
are not transactional if a child raises. Constructor name validation is eager
(unlike sklearn's fit-time validation), and fit validates again after public
field edits. Reserved names match sklearn's constructor parameters. This API
uses two typed arguments instead of Python's list of `(name, estimator)` pairs.

Normal fit uses the stored instances directly, corresponding to `memory=None`.
Repeated and failed fits preserve each child's own reset rules. The pipeline's
fitted query delegates to its final estimator, with the passthrough handling
described above. A failed prefix refit can therefore
leave that query true while prediction fails in the prefix, as in the reference.
Clone delegates to each child hook, including any documented frozen-estimator
exception. The pipeline does not cache a separate fitted flag.
When both steps implement `Copyable`, `pipe.copy()` copies both child
instances with their fitted state. Pipelines with a move-only step still support
configuration cloning through the child's clone hook.

## Feature names

`get_feature_names_out(input_features=None)` forwards names through the prefix
and then the final estimator, including nested pipelines. Each step must opt
into the shared `UnionFeatureNames` trait (also used by
FeatureUnion). Its signature is
`get_feature_names_out(self, input_features: Optional[List[String]] = None)
raises -> List[String]`. The historical name remains an alias of `moxie._feature_metadata.FeatureNamesOut`.
`ColumnTransformer` implements this optional-name contract directly. `None` uses
learned/default names; an explicit empty list is validated as supplied.

```mojo
# Both children must provide UnionFeatureNames.
var input_names: List[String] = ["height", "width"]
var output_names = pipe.get_feature_names_out(input_names.copy())
var default_names = pipe.get_feature_names_out()
```

Children determine default names, output ordering, and fitted/input validation.
Pipeline does not add step prefixes, remove duplicate names, or impose a fitted
check of its own. Empty lists are forwarded as supplied. Missing capabilities
raise an AttributeError-style error identifying the step; earlier child errors
propagate first. A final predictor without feature names therefore raises.
Request names for just the prefix with
`pipe.slice[stop=-1]().get_feature_names_out(...)` when the prefix supports
feature names.

The native result is an owned `List[String]`, rather than NumPy's string array;
input names are borrowed and are not mutated by the container. Native contracts
and seven exact-string comparisons against local scikit-learn cover explicit,
default, empty and duplicate names, nesting, cloning and refitting, with separate
checks for unsupported children and child validation failures.

## Input feature count

Supervised and unsupervised pipelines both expose `pipe.n_features_in_()`.
It delegates to the first step through the existing
`UnionInputFeatures` trait. Like FeatureUnion, this is a method in Mojo rather
than a Python property. Children expose `n_features_in_(self) raises -> Int`.
The value is the first step's input width, even when that step changes the
number of columns. A FeatureUnion prefix uses its own first-branch rule.

For constituents with a stored attribute, `InputFeatureCount` from
`moxie._feature_metadata` instead exposes `get_n_features_in(self) raises -> Int`.
`ColumnTransformer` implements it while retaining its public `n_features_in_`
attribute. Pipeline and FeatureUnion recognize both count contracts and also
implement `InputFeatureCount` themselves, so `FrozenEstimator` can read their
input counts through `get_n_features_in()`.

No count or fitted flag is cached by Pipeline. The first step decides whether
the count is available; it can remain available while the final estimator is
unfitted. Refitting, replacing the prefix, and child failures therefore take
effect immediately. A prefix without either feature-count capability raises an explicit
AttributeError-style error naming that step. Clone follows the child's clone
semantics, normally leaving the count unavailable until fit.

Float32/Float64 tests cover a dimensionality-changing fixture, cloning, refits,
child replacement and failure, unsupported prefixes, and a FeatureUnion prefix
followed by a nested Pipeline with the real DummyRegressor. Six exact count
comparisons run against the pinned scikit-learn implementation.
Transformer-only pipelines have exact count comparisons for prefix-only fit,
clone and refit with a different input width in both dtypes.

## Scoring

`pipe.score(X, y, sample_weight=None)` is available when the final estimator
implements the foundation `SupervisedScorer` trait. Such a Pipeline also conforms
to `SupervisedScorer`, including when the final estimator is another Pipeline.
The target and weight types come from the final estimator. Unlike Python's
optional `y`, this supervised API requires `y`, following the foundation trait.

```mojo
var score = pipe.score(X_test, y_test)
var weighted_score = pipe.score(X_test, y_test, sample_weight=weights.copy())
```

Scoring checks pipeline fitted state, transforms `X` through the prefix, and
delegates directly to the final estimator. It does not fit any step or call
`predict`. Targets and weights are forwarded unchanged and only the final
estimator receives weights. The child owns score semantics, including accuracy
or R², validation, and configuration-dependent errors. Pipeline conforms to
`ClassifierMixin` when its final estimator does, including through nesting.
This lets classifier adapters consume the entire pipeline.

For a terminal scorer that implements `FitScoreMetadataRequestProvider` and
has a copyable weight type, use the explicit routing overload:

```mojo
_ = pipe.estimator.set_score_request(sample_weight=String("validation_weight"))
var score = pipe.score(X_test, y_test, metadata={"validation_weight": weights.copy()})
```

When the final estimator is another supervised Pipeline, set the request on
the innermost scorer and supply the dictionary to the outermost Pipeline.
For one level of nesting, set the request on `pipe.estimator.estimator`.
The outer Pipeline resolves the terminal scorer's current request before
transforming `X`, then forwards the resolved weights through its final steps.

The dictionary uses the final scorer's weight type. An empty dictionary uses
ordinary unweighted scoring. The pipeline validates supplied keys before
transforming `X`. The standard key raises `UnsetMetadataPassedError` for an
unset request. Declined, unknown, or extra keys raise `TypeError`. Pass only
the supplied key when using an alias, such as `validation_weight` above.

Scoring accepts transform copy requests through a separate
`copy_metadata: Dict[String, Bool]`. Mojo uses typed dictionaries for
copy flags and sample weights.

```mojo
_ = pipe.transformer.set_transform_request(copy=String("scaler_copy"))
var score = pipe.score(
    X_test, y_test,
    copy_metadata={"scaler_copy": False},
    metadata={"validation_weight": weights.copy()},
)
```

Pass all prefix copy keys to the outermost `score` call, including keys
from nested transformer prefixes and nested supervised final pipelines.
Distinct aliases let steps receive different values. A shared key supplies
the same value to every step that requests it. Steps without a supplied
request use their ordinary `transform`. Both Boolean values count as
supplied metadata. A standard
`"copy"` key raises for an unset request, and any unconsumed key raises
`TypeError` before the pipeline transforms the input.

Use `copy_metadata` on its own for unweighted scoring or with an explicit
`sample_weight`. Supply both dictionaries to route copy and score weight
requests. StandardScaler preserves the input array even when its request
resolves to `False`.

Unsupported final estimators fail at compile time; ordinary fit/predict remains
available. The foundation scoring trait includes optional weights, so a native
scorer that cannot accept them must reject nonempty weights explicitly.
Optional-target scoring follows the [unsupervised final estimator contract](#unsupervised-final-estimators).

Tests compare four exact scalar delegation cases and real DummyRegressor R²
with and without weights in Float32/Float64 against local scikit-learn. The
dense fixtures yield exactly representable scores. Native contracts also cover
unfitted/failed-fit behavior, clone and parameter updates, invalid targets and
weights, conditional trait dispatch, and missing-score compilation failure.

## Final-step sample weights

When the final estimator conforms to `WeightedSupervisedEstimator`, the
pipeline also conforms to that trait and accepts
`pipe.fit(X, y, sample_weight=weights)`. Nested pipelines forward the same
argument through their final estimators. To use sklearn's step-qualified
spelling, pass a typed dictionary in place of Python keyword expansion.

```mojo
_ = pipe.fit(X, y, fit_params={"regressor__sample_weight": weights.copy()})
```

The key uses the current terminal step name. If an outer pipeline names this
pipeline `tail`, the key is `tail__regressor__sample_weight`. Both forms fit
the prefix with its ordinary inputs and target and let the final estimator
validate the borrowed weights. An empty `fit_params` dictionary or an ordinary
`fit(X, y)` fits without weights. The dictionary overload checks the entire
key set before fitting any step and raises `ValueError` for an unexpected
key. Both overloads require a weighted final estimator. The dictionary also
requires its weight type to be copyable and destructible.

Float32 and Float64 tests use StandardScaler and DummyRegressor to compare
direct and nested weighted fits and an unweighted refit against pinned
scikit-learn. Predictions agree exactly on these fixtures. The unweighted
scaler output is compared within `2e-6` for Float32 and `1e-12` for Float64 to
allow rounding differences in standardization. Native tests also check
generic trait dispatch, cloning, borrowed inputs, renamed nested steps, and
validation of keys before any prefix is fitted.

## Fit sample-weight requests

A supervised Pipeline with a regression terminal implements `RegressorMixin`,
so a copyable pipeline can serve as the regressor of
[TransformedTargetRegressor](../compose/target/api.md#fit-sample-weight-requests).

`Pipeline.fit(X, y, metadata=...)` routes sample weights requested by the
prefix, the final estimator, or both. A prefix with a single request needs
`FitMetadataRequestProvider` and either `WeightedFitTransformer` or
`WeightedUnsupervisedEstimator`. A final estimator with a single request
needs `WeightedSupervisedEstimator` and either fit request provider trait.
For example, StandardScaler and IsotonicRegression can request different
weights. Final estimators implementing `FitWeightRouter` can route multiple
requests, as in [calibration](../calibration/family.md#pipeline-fit-metadata).

A [ColumnTransformer prefix](../compose/columns/api.md) can route the
requests of its configured branches and remainder. Pass their aliases to
the enclosing pipeline along with any later steps' aliases. The same prefix
works with `fit` and `fit_transform` on a transformer-only pipeline.
Use the column transformer's dtype for the weight arrays. With native
table input, first convert the prefix with `as_table_transformer()`.

```mojo
_ = pipe.transformer.set_fit_request(sample_weight=String("scale_weights"))
_ = pipe.estimator.set_fit_request(sample_weight=String("model_weights"))
_ = pipe.fit(X, y, metadata={
    "scale_weights": scale_weights.copy(),
    "model_weights": model_weights.copy(),
})
```

Use `True` for the standard `sample_weight` key or a string for an alias.
Several steps can request the same key. A step that declines its request can
still participate in a fit where another step consumes the key. An unset
request raises for the standard key. The pipeline checks requests and all
supplied keys before fitting any step. Each step validates the values it
receives.

The explicit, typed dictionary selects routing per call. It uses a single
copyable weight type, which normally matches each requesting step's weight type.
When the prefix takes Float32 or Float64 NuMojo weights and a final estimator
such as GaussianNB takes `List[Float64]`, supply the prefix's array type.
The pipeline reads the final estimator's weight vector in logical order,
including strided views, and widens Float32 values exactly into the list.
An empty dictionary uses ordinary unweighted fit. If the final estimator
is itself a predictive pipeline, pass all request keys to the outer
`fit` call. This works with the three-argument `make_pipeline` and with
explicitly nested final pipelines. Access the inner requests through
`pipe.estimator.transformer` and `pipe.estimator.estimator`. Use each
request's alias directly as a key. The `fit_params` overload above uses
step-qualified names.

Supervised pipelines accept a `Dict[String, Bool]` for transform copy
requests in `fit(X, y, metadata=...)` and `fit_transform(X, y, metadata=...)`.
Both methods route to prefixes that fit and then transform, such as
`FrozenEstimator`, including those inside a supervised pipeline or
`FeatureUnion` prefix. The training projection also routes to a final step
that fits and then transforms. For nested supervised pipelines, pass each
training alias to the outer call. A fused step follows its own
`fit_transform` contract. Unknown keys, including aliases used only for
inference by a fused step, and unset requests raise before fitting. An empty
Boolean dictionary uses the corresponding ordinary method. To route both types
during supervised fit, use
`fit(X, y, metadata=weight_requests, copy_metadata=copy_flags)`. Both
dictionaries are checked before training starts. The flags apply to prefix
transforms, including within a nested `ColumnTransformer`, while weight
requests can apply to both prefixes and the final estimator. If either
dictionary is empty, the single-dictionary overload handles the other one.
The dense training projection accepts the same pair of typed dictionaries in
`fit_transform(X, y, metadata=weight_requests, copy_metadata=copy_flags)`.
It routes copy flags through the training transforms, including a final step
that fits and then transforms. The supervised target is required. For an
NDArray target, pass an `Optional` containing the array, as with the other
`fit_transform` overloads.

When a supervised `Pipeline` is itself a transforming prefix, pass its fit
weight and training copy aliases to the outer call. Both pipelines use the
same target type, and their requesting steps use compatible weight types.

For example, a pipeline with a fitted frozen PLS prefix whose transform
request is aliased as `"projection_copy"` can use
`pipe.fit(X, y, metadata={"projection_copy": False})`.
The pipeline borrows the input. A mutable-only transform uses an independent
dense workspace, so the training array and any shared backing storage retain
their values. The [frozen metadata parity check](../../tests/frozen/compare_metadata_routing.py)
compares nested and strided training cases with the pinned scikit-learn reference.
The pinned sklearn pipeline raises `KeyError: 'fit'` in its terminal
fit-then-transform path. The comparison checks that error and uses the
reference steps' explicit fit and routed transform calls for the numerical
result.

The [fit metadata parity check](../../tests/pipeline/fit_metadata_parity.py)
compares predictions and scaler means with pinned scikit-learn in Float32
and Float64, including shared keys, distinct aliases, and nested refits.
With the locked toolchain active, compile and run that check from the root:

```sh
python shared/assembly/tools/assemble_family.py --consumer "$PWD" \
  --lock "$PWD/DEPENDENCIES.json" --output "$PWD/builds/deps"
mkdir -p builds/tests/pipeline
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/pipeline \
  -I tests/compose/support tests/pipeline/test_pipeline_fit_metadata.mojo \
  -o builds/tests/pipeline/test_pipeline_fit_metadata
python tests/pipeline/fit_metadata_parity.py
```

For a pipeline with an unweighted final transformer such as LDA, the prefix
fit request also applies to `fit_transform(X, y, metadata=...)`,
`fit_transform_table(X, y, metadata=...)`, and
`fit_transform_output(X, y, metadata=...)`. Each method uses the weighted
prefix output to fit the final step and return its training projection.

A `FrozenEstimator` wrapping a fitted StandardScaler can request the same fit
metadata as a regular scaler. The pipeline passes its resolved weight to the
prefix's `fit` and then calls `transform` with the existing scaler statistics.

When the final estimator itself requests fit weights, as isotonic regression
does, `fit_transform`, `fit_transform_table`, and `fit_transform_output` accept
the same typed dictionary as `fit`. They resolve all supplied keys before
fitting either step. The prefix produces the training intermediate once. A
weighted final fit then applies `transform`, `transform_table`, or
`transform_output` to that intermediate. The optional target and typed output
follow the corresponding unweighted method. The same key can serve multiple
requests, or each step can request its own alias. These rules also apply when
the final step is another supervised pipeline. All registered requests along
the final-step chain are resolved before any step fits, using a single weight
type across the chain.

## Probability prediction

`predict_proba(X)` is available when the final estimator implements
`ProbabilityPredictor`. `predict_log_proba(X)` separately requires
`LogProbabilityPredictor`; probability support alone does not enable it.
Pipeline conditionally conforms to those same foundation traits, so both
methods work through nested pipelines and generic capability dispatch.
When the final estimator implements `ProbabilityAvailability`, the pipeline's
`has_predict_proba()` forwards the query to that estimator. Call it before or
after fitting to check runtime settings such as SVC's `probability`.

```mojo
var probabilities = pipe.predict_proba(X_test)
var log_probabilities = pipe.predict_log_proba(X_test)
```

Each call checks fitted state, transforms the prefix, and directly invokes the
corresponding final method. Pipeline never computes logarithms, calls `predict`,
normalizes probabilities, sorts classes, or fits steps during inference. The
final estimator determines output type, shape, dtype, ordering, and validation.
Unsupported methods fail at compile time, and child errors propagate. Extra
prediction arguments and metadata routing remain absent.

Native tests and eight reference cases cover independent capabilities, nested
and fused-prefix dispatch, cloning, refits, failed fits, and real DummyClassifier
integration for Float32/Float64 inputs. Real-estimator checks include sorted
class columns, output independence, zero probabilities with negative-infinite
logs, and single-class refits. This adopted DummyClassifier returns Float64
probabilities for both input dtypes; Pipeline preserves that type. Probabilities
compare exactly on these fixtures; logarithms use rtol/atol `1e-12` to allow
native math rounding. Negative infinity must match exactly.

## Ordered class labels

`pipe.classes_()` returns the final classifier's ordered labels when the
classifier implements `ClassifierClasses`. Generic consumers can call
`get_classes()` through nested pipelines and `FrozenEstimator`. The result
uses the final classifier's target representation and is owned by the caller.
Updating it leaves the fitted classifier intact. The classifier controls when
labels become available.

Mojo exposes `classes_` as a method. Classifiers that expose only a stored
`classes_` field still provide it through `pipe.estimator.classes_`.
The [focused parity check](../../tests/pipeline/classes_parity.py) compares
class order exactly for direct and nested LogisticRegression and string-label
SVC, NuSVC, and LinearSVC pipelines, including clone independence and changed
labels on refit. It also checks frozen SVC class order and predictions from
all three SVM classifiers exactly.
LogisticRegression probability columns use `1e-12` absolute tolerance for
solver rounding.

The same check compares MLPClassifier class labels and multilabel column
indices exactly. Direct and nested pipelines return a one-dimensional array
in the classifier's declared label dtype. For multilabel targets, the result
includes every indicator column, even one with no positive examples.

LinearDiscriminantAnalysis and QuadraticDiscriminantAnalysis return an owned
`List[L]` in their declared label type, including strings. The
[discriminant analysis check](../../tests/pipeline/discriminant_classes_parity.py)
compares class order, predictions and probability columns in nested pipelines
against pinned scikit-learn. Labels and predictions match exactly. The
probability check uses an absolute tolerance of `1e-12` for solver rounding.
Run from the repository root after assembling dependencies, with Python from
the pinned scikit-learn environment.

```sh
mkdir -p builds/tests/pipeline
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/compose/support \
  tests/pipeline/test_discriminant_classes.mojo -o builds/tests/pipeline/test_discriminant_classes
python tests/pipeline/discriminant_classes_parity.py
```

GaussianProcessClassifier forwards an owned one-dimensional array in its
configured label dtype. The
[Gaussian process check](../../tests/pipeline/gaussian_process_classes_parity.py)
compares ordered classes, predictions and probability columns from nested
StandardScaler pipelines, plus clone independence and refitting with new
labels. Probability columns use an absolute tolerance of `1e-10` for
rounding in the Laplace posterior and probability approximation.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/compose/support \
  tests/pipeline/test_gaussian_process_classes.mojo -o builds/tests/pipeline/test_gaussian_process_classes
python tests/pipeline/gaussian_process_classes_parity.py
```

All five Naive Bayes classifiers preserve the chosen label domain through
`pipe.classes_()`, including numeric arrays, `StringTarget` and the default
`List[Int]`.
The [GaussianNB parity check](../../tests/pipeline/heterogeneous_compositions_parity.py)
compares numeric classes and their probability columns in a two-step pipeline,
and checks string class order before and after refitting a nested pipeline.

KMeans can also feed its cluster-distance features directly to GaussianNB.
Use the same dtype for both steps, such as `KMeans[DType.float32](10)` and
`GaussianNB[dtype=DType.float32]()`. If the dtypes differ, pipeline construction
fails at compile time with `pipeline intermediate types must match`.
The [KMeans and GaussianNB parity check](../../tests/pipeline/kmeans_gaussian_nb_parity.py)
compares class order, held-out predictions, and probability columns for both
dtypes, including a cloned pipeline refitted with new labels and smoothing.
Probability comparisons allow absolute errors of `4e-6` for Float32 and
`1e-12` for Float64 to account for rounding in distances and likelihoods.

The [discrete Naive Bayes check](../../tests/pipeline/naive_bayes_classes_parity.py)
checks exact string label order and independent clones and refits for BernoulliNB,
CategoricalNB, ComplementNB and MultinomialNB in nested pipelines. It compares
probability columns with an absolute tolerance of `1e-12` for floating-point
rounding. From the repository root, build the fixture against the assembled
dependencies and run the comparison with Python from the pinned sklearn environment.

```sh
mkdir -p builds/tests/pipeline
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/compose/support \
  tests/pipeline/test_naive_bayes_classes.mojo -o builds/tests/pipeline/test_naive_bayes_classes
python tests/pipeline/naive_bayes_classes_parity.py
```

## Decision values

`pipe.decision_function(X)` is available when the final estimator implements
the foundation `DecisionFunction` trait. Pipeline then conforms to that trait
as well, including in nested pipelines. It checks fitted state, transforms the
prefix, and returns the final estimator's decision output directly.

The child determines the result type, rank, dtype, sign convention, and column
order. Pipeline does not call `predict`, convert decisions into probabilities,
or assign classifier semantics. Unsupported final estimators fail at compile
time; child errors propagate. Extra method arguments and metadata routing are
not supported.

Eight exact reference comparisons use explicit dispatch/shape fixtures: four
scalar cases and four dense cases spanning Float32/Float64 and rank-1/rank-2
outputs. Native contracts additionally cover cloning, parameter changes,
unfitted and failed-fit behavior, invalid inputs, empty output rows, independent
result storage, and conditional capability dispatch. These fixtures validate
composition; no new decision-producing statistical estimator is implemented.

## Per-sample scores

`pipe.score_samples(X)` is available when the final estimator implements
`SampleScorer`. Pipeline conditionally conforms to that foundation trait, so
the method also works through nested pipelines and generic trait dispatch.
After checking fitted state, it transforms the prefix and directly returns the
final estimator's scores, preserving their type, dtype, shape, order, and signs.
It does not aggregate scores, call `predict`, or infer density/outlier semantics.

Unsupported final estimators fail at compile time; child errors propagate.
Optional-target pipelines also forward `score_samples` through the same trait.
`score_samples` support does not imply `score` support.

Six exact comparisons with local scikit-learn cover scalar dispatch, cloning
and refits, fused prefixes, nesting, and dense Float32/Float64 sample order.
Native contracts additionally cover failed fits, invalid shapes, empty rows,
output ownership, and capability rejection. These are explicit composition
fixtures, not implemented density or outlier algorithms.

## Factories

`make_pipeline(transformer, estimator)` builds the two-stage Pipeline with
sklearn's automatic names. The factories lowercase reflected type names and
append `-1`, `-2`, ... on collision. Estimators backed by a shared struct,
such as `PLSRegression` and `CCA`, can supply their public class name through
`EstimatorClassName`. `make_union(a)`, `make_union(a, b)`, and
`make_union(a, b, c)` build a flat FeatureUnion the same way and accept
`n_jobs`, `verbose` and `verbose_feature_names_out`; select Float32 branches
with `make_union[DType.float32](...)`.

```mojo
from moxie.pipeline import make_pipeline, make_union
var pipe = make_pipeline(StandardScaler(), SVC())   # "standardscaler", "svc"
var pcr = make_pipeline(StandardScaler(), PCA(n_components=2), LinearRegression())
var union = make_union(PCA(n_components=1), StandardScaler(), PCA(n_components=2))
# branches "pca-1", "standardscaler", "pca-2"
```

The three-argument overload takes two transformers and a supervised predictor.
It assigns automatic names across all three arguments and returns a
`Pipeline[A, Pipeline[B, E]]`. The inner pipeline is the outer step named
`tail` (or `tail-1` if the first step is named `tail`).
Use `pcr.flat_steps()` for a read-only view of the three estimators in execution
order. `len(steps)` is three, `steps.names()` returns the automatic names, and
`steps.step[1]()` and `steps.named_step[PCA[]]("pca")` both borrow the fitted
PCA. Indices are compile-time integers and can be negative. Name lookup takes
the expected estimator type. The pipeline must outlive the view and any
borrowed step.
Use `pcr.flat_slice[stop=-1]()` for the scaler and PCA, `pcr.flat_slice[1]()`
for the PCA and regressor, or `pcr.flat_slice[]()` for all three steps. The
compile-time bounds are half-open, support negative indexing and are clipped
to the three-step range. Only stride 1 is supported. The slice borrows the
original fitted steps and reads through to later fits of the source. Use
`step[index]()` or `named_step[Estimator](name)` within the selected range.
Nonempty flat slices expose the same inference methods as immediate slices.
Pass data in the first selected step's feature space for forward methods.
`pcr.flat_slice[stop=-1]().transform(X)` returns the scaled PCA scores.
Fitted status follows the last selected step other than passthrough. Empty
slices and slices containing only passthrough steps report fitted status.
Both steps of a two-step flat prefix must implement `InverseTransformer`.
For StandardScaler followed by PCA,
`pcr.flat_slice[stop=-1]().inverse_transform(scores)` reconstructs rows in the
original feature space. The [inverse transform comparison](../../tests/pipeline/slice_inverse_parity.py)
checks immediate and flat slices, including after refit, against pinned
scikit-learn. Absolute tolerances of `1e-5` for Float32 and `1e-12` for Float64
allow for PCA and scaling roundoff.

The [slice response comparison](../../tests/pipeline/slice_responses_parity.py)
checks log probabilities and decisions from LogisticRegression and sample
scores from LocalOutlierFactor against pinned scikit-learn. It uses absolute
tolerances of `1e-7` for solver rounding and `1e-12` for scaling and
neighbor-distance rounding.

Use the flat step name to read and update its constructor configuration.

```mojo
var params = pcr.get_flat_step_params[PCA[]]("pca")
params.n_components = ComponentCount(1)
_ = pcr.set_flat_step_params[PCA[]]("pca", params).fit(X, y)
```

Import `ComponentCount` from `moxie.decomposition._pca`. This typed record update
corresponds to sklearn's `set_params(pca__n_components=1)`. The getter returns
an owned record and forwards `deep` to the selected child. The setter applies
the record only to that child, following its state-reset rules. Missing names
raise `KeyError` and a mismatched estimator type raises `TypeError`. If direct
field edits introduce a duplicate name, both methods resolve the last matching
step in execution order.

For PCR cross-validation, use `DenseSupervisedAdapter` with the pipeline type
and its dense target dtype. To search over component counts, give the adapter
a typed parameter function that maps `pca__n_components` to the `pca` step
using the record update above. The
[PCR search example](../../tests/pipeline/three_step_parity_driver.mojo) passes
that adapter to both `cross_val_score` and `GridSearchCV`. Its
[parity test](../../tests/pipeline/three_step_parity.py) checks fold scores,
candidate ranks, the selected component count and held-out predictions from the
refitted pipeline against pinned scikit-learn in Float32 and Float64.

The three-argument factory also accepts two optional-target transformers and
an unsupervised final estimator. For example,
`make_pipeline(StandardScaler(with_std=False), StandardScaler(with_mean=False), PCA())`
returns an `UnsupervisedPipeline[A, UnsupervisedPipeline[B, E]]`. Pass only
`X` or pass `None` as the target. In this example the scalers are named
`standardscaler-1` and `standardscaler-2`, and the PCA step is available
through `pipe.flat_steps().named_step[PCA[]]("pca")`. Both three-step factory
forms support `flat_slice` and the flat parameter methods. The regular `slice`
method, immediate step access and pipeline-wide `get_params` and `set_params`
follow the typed nesting. The same parity test checks training and held-out
projections, inverse transforms, scores and clone refits.

Mojo uses fixed-arity overloads because each step has its own static type.
Other sequences can nest typed pipelines explicitly. Pipeline does not implement
`memory`, `transform_input` or `verbose`.

## Supervised predictors with transforms

`Pipeline` implements `FitTransformer` when the final predictor implements
`FitTransformer` or `TransformerMixin`. Each step uses its fused method when
available and otherwise fits then transforms. A training-only pipeline can
serve as the final predictor of a nested pipeline and still supports
`predict`. Inference-time `transform` and `TransformingPipeline` require
`TransformerMixin` on the final predictor. A prefix always needs an
inference-time transform. Supervised pipelines require `y` for training.
Omitting it from the shared `FitTransformer` signature raises `ValueError`
before either step is fitted.

```mojo
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

var pipe = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=2))
var training_projection = pipe.fit_transform(X, y.copy())
var query_projection = pipe.transform(X_query)
var predictions = pipe.predict(X_query)
```

When the final estimator implements `moxie.base.LabeledTransformer`, a supervised
pipeline also exposes `fit_transform_table(X, y)` and `transform_table(X)`.
The prefix processes the usual pipeline input and the final estimator supplies
the labeled result. For example, the pipeline above returns an LDA
`ColumnTable` with component names from these methods. Callers select labeled
output through the method name so the return type is known at compile time.

When the final estimator implements `moxie.base.ConfigurableTransformOutput`,
the supervised pipeline also exposes `transform_output` and
`fit_transform_output`. With LDA, `transform="table"` selects a native
`ColumnTable` and `transform="default"` selects the dense NDArray. These methods
return the final estimator's variant. An omitted mode or `None` keeps the
current selection.

```mojo
var pipe = make_pipeline(
    StandardScaler(), StandardScaler(), LinearDiscriminantAnalysis(n_components=2),
)
var training = pipe.set_output(transform="table").fit_transform_output(X, y)
var projected = pipe.transform_output(X_query)
```

`set_output` configures the public output of each supporting step in order,
including steps in nested pipelines. A predictive Pipeline with a configurable
prefix also exposes this method. Each step keeps its selection when its clone
preserves output configuration.
Pipeline execution continues to exchange the statically typed results of
`transform` and `fit_transform`. The Pipeline's output methods use the final
step's selected container. To inspect a prefix's selection, call that step's
`transform_output` directly.

Pass `metadata: Dict[String, Bool]` to supervised `fit_transform_table`
or `fit_transform_output` to route copy requests through training prefixes,
including prefixes in nested supervised pipelines. As with `fit`, a prefix
can consume requests during its separate transform or through its own
training router. The pipeline validates all keys before fitting and calls
the final estimator's native training output method. When a mutable dense
prefix receives `copy=False`, it works on an owned copy because the training
input is borrowed.

When the supervised pipeline supports both training routes, pass the
sample-weight dictionary as `metadata` and the Boolean dictionary as
`copy_metadata` in the same `fit_transform_table` or `fit_transform_output`
call. This also applies to nested supervised pipelines. Both dictionaries
are validated before any step fits.

When the supervised pipeline supports joint group and sample-weight routing,
pass the group dictionary as `groups_metadata` and the weight dictionary as
`metadata`. The same dictionaries work with `fit`, `fit_transform`,
`fit_transform_table`, and `fit_transform_output` when the final step supports
the requested output. Both dictionaries are validated before training, and
the final step receives the cross-fitted training features. See the
[grouped mixed-table LDA example](../discriminant_analysis/api.md#grouped-mixed-table-training).

All four supervised training methods also accept
`copy_metadata: Dict[String, Bool]` alongside both dictionaries. For example,
a mixed-table transformer can send row groups to a TargetEncoder while a
numeric branch routes copy flags to a frozen scaler and sample weights to its
trainable scaler. A nested pipeline can consume further copy aliases and
weights from the same call. The pipeline checks the three sets of keys before
training. A dense transform that receives `copy=False` works on owned storage
when the pipeline borrows its input.

Transformer-only `fit` accepts the same three dictionaries when a mixed-table
adapter is the direct prefix and only that prefix supports group routing.
Weights can also reach a final estimator that requests them. For example,
`StandardScaler` can weight the cross-fitted columns using its own alias.

When a prefix implements `TransformCopyRequestProvider`, the pipeline can route
its `copy` request through `metadata: Dict[String, Bool]`. With LDA as the final
estimator, `transform`, `transform_table`, and `transform_output` accept this
dictionary for the immediate prefix.

```mojo
_ = pipe.transformer.set_transform_request(copy=String("scaler_copy"))
var labeled_query = pipe.transform_table(X_query, metadata={"scaler_copy": False})
var predictions_with_metadata = pipe.predict(X_query, metadata={"scaler_copy": False})
```

For `transform`, either step can be a nested pipeline. In both `Pipeline` and
`TransformerPipeline`, steps that receive a pipeline intermediate can request
a copy flag through `MutableTransformCopyRequestProvider`. For example, a
frozen PLS regressor following StandardScaler can use `copy=False` on the
scaled array, including when PLS is the first step of a nested tail. For a
first step that only implements the mutable provider, the pipeline can route
an explicit flag on a Float32 or Float64 NDArray by making an independent
workspace. Use `transform_inplace(X, metadata=...)` to allow a first step that
supports mutation to act on `X` directly. Without a flag for that step, the
pipeline calls its ordinary transform. A mutable step can change the storage
of an intermediate when a custom prefix returns a shared view. Both entry
points also work through `FrozenEstimator` when the wrapped pipeline supports
copy routing.
Both `transform_table` and `transform_output` route copy flags through nested
transformer prefixes and prefixes of nested supervised pipelines. A nested
step that receives an intermediate supports the mutable copy provider. For
example, in `make_pipeline(scaler, FrozenEstimator(fitted_pls), final_pls)`,
set a transform request on the PLS model before freezing it and pass its
alias to either projection method. Pass all copy keys to the outermost call.
Distinct aliases allow different flags, and a shared key reaches every step
that requests it. The pipeline validates all keys before applying any
transform. A terminal can implement the copy provider for its selected or
labeled projection. StandardScaler implements the borrowed-input providers
and returns owned results for both flags. PLSRegression, PLSCanonical and CCA
implement the mutable providers. Set
`pipe.estimator.set_transform_request(copy=String("pls_copy"))` on a pipeline
ending in PLSRegression, then call either projection method with
`metadata={"pls_copy": False}`. The final step may normalize the mutable
intermediate in place.

When a mutable-only first step receives a routed copy flag on a floating
NDArray, both methods use an independent workspace. To allow the first step
to mutate the caller's array, pass a mutable input to
`transform_table_inplace(X, metadata=...)` or
`transform_output_inplace(X, metadata=...)`. For example, a first step of
`FrozenEstimator(fitted_pls)` normalizes X in place when its request resolves
to `False`. With `True` or no flag for that step, it preserves X. This opt-in
matches the caller-visible mutation of scikit-learn's routed `copy=False`.
Both in-place methods validate all metadata before running any transform.

The [PLS composition parity check](../../tests/cross_decomposition/composition_parity.py)
covers both copy flags in nested supervised pipelines with Float32 and Float64
inputs, caller-visible mutation with a frozen PLS first step, and labeled
output from a transformer-only pipeline.

```mojo
var nested = make_pipeline(
    StandardScaler(), StandardScaler(), LinearDiscriminantAnalysis(n_components=2),
)
_ = nested.fit(X, y)
_ = nested.transformer.set_transform_request(copy=String("outer_copy"))
_ = nested.estimator.transformer.set_transform_request(copy=String("inner_copy"))
_ = nested.set_output(transform="table")
var projected = nested.transform_output(X_query, metadata={"outer_copy": True, "inner_copy": False})
```

`predict` accepts transform copy requests from each prefix in a nested
supervised pipeline and the final estimator's request if it implements
`PredictCopyRequestProvider`. Pass all aliases in one `Dict[String, Bool]`.
A key shared by several steps reaches each step that requests it. The final
predictor receives the last transform's output, which it may modify when its
contract allows `copy=False`.

`predict`, `score`, `predict_proba`, `predict_log_proba` and
`decision_function` also route requests to mutable transformers that receive
an intermediate from a preceding step. For example, a frozen
PLSRegression at the start of a nested final pipeline can center the result
returned by an outer StandardScaler in place. These methods also route
requests to a mutable-only first step on a Float32 or Float64 NDArray. They
pass the flag on the independent workspace and preserve the caller's array.
In scikit-learn a first transformer can modify the caller's array when
passed `copy=False`.

`predict_proba`, `predict_log_proba` and `decision_function` also take the
Boolean metadata dictionary when the final estimator supports the method.
The outermost call validates the dictionary before applying any transform.
All four methods route requests through nested transformer prefixes and
prefixes of nested supervised final pipelines. Labeled projections can also
route copy requests through nested transformer prefixes. The
[nested inference parity check](../../tests/pipeline/nested_copy_inference_parity.py)
compares these methods, labeled projection values and scoring against pinned
scikit-learn with Float32 and Float64 inputs. Build
`tests/pipeline/test_pipeline_nested_copy_inference.mojo` into
`builds/tests/pipeline/test_pipeline_nested_copy_inference` with the pipeline
and Compose support test include paths before running the script.

A request of `True` uses the standard key `"copy"`. An empty dictionary uses
the ordinary method. Supplying `"copy"` with an unset request raises
`UnsetMetadataPassedError`, and unconsumed keys raise `TypeError`.
StandardScaler's borrowed-input transform always produces a separate result.
Use its explicit `transform_inplace` method for mutation.

Availability can also depend on the estimator's configuration. LDA's
`lsqr` solver raises on projection. The discriminant analysis parity suite
checks training and held-out projections in both dense floating-point dtypes.
The [training-only parity check](../../tests/pipeline/supervised_training_transform_parity.py)
compares exact scalar outputs for fused dispatch, prediction, refits and nesting
against the pinned scikit-learn pipeline.

## Transformer-only pipelines

`TransformerPipeline(first, last)` is a concrete implementation of the
`TransformingPipeline` capability. `make_pipeline(first, last)` selects
it for two transformers with optional-target `fit`. The pipeline is copyable
when both children are copyable. The first output and last input must match.
The optional target follows the final step's type. A prefix with a different
target type receives `None`. The pipeline prefers each child's `fit_transform`
where a transformed result is needed.

```mojo
from moxie.impute import SimpleImputer
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

var numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
var transformed = numeric.fit_transform(X)
var names = numeric.get_feature_names_out()
```

Use the transformer-only pipeline as a ColumnTransformer branch or nest
two pipelines for more steps. It shares the predictive pipeline's typed
parameter records, clone semantics and feature-name forwarding. The fitted
query follows the final step. `fit` fits that step and `fit_transform`
also returns its result.

If the final step implements `LabeledTransformer`, use `transform_table`
and `fit_transform_table` to get its statically typed labeled result.
If it implements `ConfigurableTransformOutput`, use `set_output` with one of
its supported modes, then call `transform_output` or `fit_transform_output`.
These capabilities also forward through a nested final pipeline.

```mojo
from moxie.preprocessing import PolynomialFeatures

var poly = make_pipeline(StandardScaler(), PolynomialFeatures())
var training = poly.fit_transform_table(X)
_ = poly.set_output(transform="table")
var selected = poly.transform_output(X_query)
```

`set_output` reaches every step that supports output configuration, including
nested prefixes and final steps. For PolynomialFeatures, `"table"` selects a
native `ColumnTable` and `"default"` selects the dense array. Each step controls
which output modes it accepts. Pipeline intermediates follow the types declared
by their ordinary `transform` and `fit_transform` methods. The imputer
[parity check](../../families/impute/algorithms/iterative/tests/pipeline_output_parity.py)
compares native table names, shapes and values with pinned scikit-learn's
pandas output where both steps generate the same positional feature names.

Use `fit(X, metadata=...)`, `fit_transform(X, metadata=...)`,
`fit_transform_table(X, metadata=...)`, or
`fit_transform_output(X, metadata=...)` to send sample weights to requesting
training steps, including steps inside nested pipelines.
Set each request with `set_fit_request(sample_weight=...)`. The pipeline
validates all supplied keys before fitting any step.

```mojo
_ = poly.transformer.set_fit_request(sample_weight="scale_weight")
var weighted = poly.fit_transform_table(X, metadata={"scale_weight": weights})
_ = poly.fit(X, metadata={"scale_weight": weights})
```

Mojo callers pass a typed dictionary through the `metadata` keyword. Its one
weight type must match the routing-capable steps. The ordinary
`fit_transform` path uses a step's weighted `fit_transform` when available,
or calls weighted unsupervised `fit` followed by `transform`. Prefix weights
also work with a training-only final step such as `ClassicalMDS`.
An optional-target pipeline that supports both kinds of routing accepts
`fit_transform(X, metadata=weight_requests, copy_metadata=copy_flags)`.
Both dictionaries are checked before the first step fits. A nested dense
`ColumnTransformer` can consume both dictionaries in the same branch, including
when it takes a named table through `as_table_transformer()`. An empty
dictionary delegates to the overload for the other dictionary.
For `fit`, the terminal estimator receives its requested weight through
`WeightedUnsupervisedEstimator.fit` when it supports that trait. A terminal
transformer implementing `UnsupervisedFitWeightRouter`, such as IterativeImputer
with a routing-capable regressor, can receive multiple requested aliases in
the same call. This also works when the terminal transformer is inside a
nested TransformerPipeline.
The labeled and selected training methods route weight aliases to terminal
estimators that implement `FitTransformProjectionWeightRouter`. This includes
IterativeImputer with a routing-capable regressor and column transformers with
requesting branches. Both methods return the weighted training result, including
when the imputer samples from a posterior.
`fit_transform_table` returns an owned native table. `fit_transform_output`
uses the configured output mode. Steps that only support weighted terminal fit
still use weighted `fit` followed by the corresponding projection.
An empty dictionary uses the ordinary training path.

Optional-target `fit` and `fit_transform` also accept a
`Dict[String, Bool]` to route copy requests during training. For example,
a prefix that wraps a fitted scaler in `FrozenEstimator` can receive its
aliased request through `fit(X, metadata={"scale_copy": False})`.
`fit` routes through the prefixes of nested pipelines and calls ordinary
fit at the terminal estimator. `fit_transform` includes a terminal
transform when that step fits then transforms. A step's fused
`fit_transform` uses its ordinary training arguments. The pipeline
validates all supplied keys before fitting. Mutable-only dense transforms
receive an independent workspace so either flag preserves the caller's
input, including strided views.

Optional-target `fit_transform_table` and `fit_transform_output` accept
the same Boolean dictionary for training prefixes, including prefixes
inside a nested final pipeline. A final column transformer also routes
these flags to its branches. An empty Boolean dictionary uses the
ordinary training path. For example,
`pipe.fit_transform_table(X, metadata={"scale_copy": False})` routes the
frozen scaler's alias and returns the final transformer's labeled data.
Both methods also accept weights and copy flags together, for example
`pipe.fit_transform_output(X, metadata=weight_requests, copy_metadata=copy_flags)`.
The pipeline validates both typed dictionaries before training. Weights reach
requesting training steps and copy flags reach requesting prefix transforms,
including inside a nested final pipeline. When a column transformer is the
final step, both dictionaries also reach its requesting branches in the same
training pass. When either dictionary is empty, the pipeline uses the overload
for the other dictionary.

The labeled and selected projection methods also accept
`metadata: Dict[String, Bool]` when the pipeline has a compatible copy
request. Set the request on a prefix step or on a final step that implements
the corresponding borrowed-input or mutable projection copy provider.
One dictionary reaches the requesting steps across nested pipelines.
The pipeline validates all supplied keys before any transform runs.

A frozen final step can supply labeled or selected output for inference,
including an aliased copy request. Configure the estimator's output before
freezing it. The pipeline uses that setting when returning the final result.

```mojo
_ = poly.transformer.set_transform_request(copy="scale_copy")
var routed = poly.transform_output(X_query, metadata={"scale_copy": False})
```

A mutable-only first step can use an independent Float32 or Float64 NDArray
workspace for an explicit flag. Use `transform_table_inplace` or
`transform_output_inplace` with a mutable input to let that step mutate the
caller’s data when the request resolves to `False`. A step after the first
receives the preceding transform’s intermediate, which may be a shared view.

Use `transform(X, metadata=...)` to route a `Dict[String, Bool]` to steps
that implement `TransformCopyRequestProvider`, including steps inside nested
pipelines. A step that implements `MutableTransformCopyRequestProvider` can
request a copy flag for the intermediate produced by a preceding transform.

```mojo
_ = numeric.estimator.set_transform_request(copy="scale_copy")
var query = numeric.transform(X_query, metadata={"scale_copy": False})
```

Distinct aliases pass separate flags, and a shared key reaches all requesting
steps. The pipeline checks fitted state and validates all keys before applying
transforms in forward order. An empty dictionary uses the ordinary transform.
An unexpected key raises `TypeError`. Supplying the standard `copy` key
with an unset request raises `UnsetMetadataPassedError`. StandardScaler's
borrowed-input transform returns an owned array for either copy flag.

When both children implement `InverseTransformer`, the pipeline exposes
`inverse_transform` through that same trait. It applies the last child's
inverse transform first, then the first child's. The
[parity test](../../tests/pipeline/transforming_parity.py) checks Float32
and Float64 output before and after refitting against the pinned
scikit-learn implementation.

When a child exposes an inverse copy request, pass a Boolean dictionary to
`inverse_transform`. Set a request on the scaler itself, including when it is
inside a nested pipeline.

```mojo
_ = pipe.transformer.set_inverse_transform_request(copy="scale_copy")
var restored = pipe.inverse_transform(transformed, metadata={"scale_copy": False})
```

The pipeline checks every key before running any inverse transform. Distinct
aliases pass separate flags, and a shared key reaches all requesting steps.
An empty dictionary uses the ordinary inverse transform. An unexpected key
raises `TypeError`. The standard `copy` key raises `UnsetMetadataPassedError`
if a receiving step's request is unset. Both Boolean values count as supplied.
StandardScaler borrows the input and always returns an owned array, so even
`copy=False` leaves the caller's array unchanged. The parity test also covers
nested routing in both dtypes.

## Unsupervised final estimators

`UnsupervisedPipeline(prefix, final)` and `make_pipeline(prefix, final)` compose
an optional-target transformer with an `UnsupervisedEstimator`. The prefix
output and final input must have the same type. The prefix receives the final
estimator's optional target when the types agree and `None` otherwise.
`UnsupervisedPipeline` and `TransformerPipeline` are two names for the same
typed engine.

```mojo
from moxie.cluster import DBSCAN
from moxie.neighbors import KernelDensity
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

var clusters = make_pipeline(StandardScaler(), DBSCAN(eps=0.5))
var labels = clusters.fit_predict(X)

var density = make_pipeline(StandardScaler(), KernelDensity(bandwidth=0.5))
_ = density.fit(X)
var log_densities = density.score_samples(X_query)
var log_likelihood = density.score(X_query)
```

Training prefers the prefix's `fit_transform` and otherwise calls its
`fit` and `transform`. The `fit(X, metadata=...)` sample-weight overload
also applies here, including when only the prefixes request weights.
For a KernelDensity final, call `set_fit_request(sample_weight=True)` and
pass the same-dtype weight vector in `metadata={"sample_weight": weights}`.
Set a prefix's request to `False` to keep its fit unweighted when the pipeline
receives `sample_weight`, or use distinct aliases to weight the prefix and KDE
separately. Pass all keys to the outermost pipeline when the KDE is nested.

`fit_predict` delegates through `FitPredictor` and returns the final
estimator's training labels directly. Use `metadata` to pass sample weights
to requesting training prefixes and finals, including steps inside nested
pipelines. A final implementing `FitPredictWeightRequestProvider` uses its
`set_fit_request` setting for both `fit` and `fit_predict`. DBSCAN, KMeans,
MiniBatchKMeans, and BisectingKMeans implement this capability. The three
KMeans variants also consume their fit requests in `fit_transform`.

```mojo
var scaler = StandardScaler()
_ = scaler.set_fit_request(sample_weight="scale_weight")
var dbscan = DBSCAN(eps=0.5)
_ = dbscan.set_fit_request(sample_weight="cluster_weight")
var clusters = make_pipeline(scaler^, dbscan^)
var labels = clusters.fit_predict(
    X, metadata={"scale_weight": scale_weights, "cluster_weight": cluster_weights},
)
```

Pass the dictionary to the outermost pipeline. `Dict[String, Weight]`
uses a single weight type, determined by the first step that supports routing
weights. Every supplied weight must match the type expected by the steps that
consume it. An empty dictionary uses ordinary `fit_predict`. Unexpected keys
and unset requests raise before any step fits.

`fit_predict` also accepts `metadata: Dict[String, Bool]` for training
prefixes that call `fit` followed by `transform`. For example, when a frozen
scaler requests the alias `"scale_copy"`, pass
`clusters.fit_predict(X, metadata={"scale_copy": False})`. Pass the keys to
the outermost pipeline even when the request comes from a nested prefix.
As with `fit`, either flag preserves the borrowed training array, including
strided views. A mutable-only transform receives an owned workspace.

When both kinds of metadata are needed, pass weights in `metadata` and
Boolean flags in `copy_metadata` to `fit` or `fit_predict`. Both dictionaries
are validated before fitting begins, and a nested pipeline can receive
requests of either kind. An empty dictionary uses the overload for the other
dictionary.

Prediction on unseen rows requires `Predictor`, independently of
`FitPredictor`. Use `predict(X_query, metadata={"scale_copy": False})`
when a prefix requests the alias `"scale_copy"` for its transform's `copy`
flag. The typed `Dict[String, Bool]` also accepts a terminal prediction copy
request if the final step implements `PredictCopyRequestProvider`. Supply all
keys to the outermost pipeline, including requests inside nested steps.
An empty dictionary uses ordinary prediction. Unknown keys and unset
requests raise before any transforms run. Mojo borrows the caller's query
immutably, so a first transform that needs mutable input receives a private
dense copy. Later steps can reuse pipeline-owned intermediates.

Optional-target pipelines also accept `metadata: Dict[String, Bool]` on
`predict_proba` and `decision_function` when the final estimator provides
the respective capability and a prefix can route copy flags. For example,
`pipe.predict_proba(X_query, metadata={"scale_copy": False})` routes the
flag to a prefix with that alias before calling the final probability
predictor. Nested prefixes, validation, empty dictionaries, and query
ownership follow the same rules as for `predict`.

The pipeline preserves the final estimator's `ClusterIdentity`, including a
frozen final step. Use `moxie.base.is_clusterer(pipe)` to query it before or
after fit.
The pipeline forwards transformation, per-sample scoring, and decision values
when the final estimator declares those capabilities. `score` follows `UnsupervisedScorer` and
uses the final estimator's aggregation. KMeans, MiniBatchKMeans and
BisectingKMeans also implement `WeightedUnsupervisedScorer`, which enables
`pipe.score(X_query, sample_weight=weights)` on direct and nested pipelines.
Supply a one-dimensional array in the final estimator's dtype with one weight
per query row. The final estimator validates the weights and computes negative
weighted inertia. Omit the keyword or pass `None` for uniform scoring. The
prefixes transform `X_query` using their fitted state.

Use `metadata` to honor the final estimator's score request. Set the request
on the innermost estimator and pass a typed dictionary to the outermost
pipeline. For a direct pipeline:

```mojo
_ = pipe.estimator.set_score_request(sample_weight=String("validation_weight"))
var score = pipe.score(X_query, metadata={"validation_weight": weights.view()})
```

`True` requests the `"sample_weight"` key, a string requests an alias, and
`False` declines weights. A canonical key with an unset request raises
`UnsetMetadataPassedError`. Unknown keys raise `TypeError`. The explicit
`sample_weight` overload bypasses request routing. Fit requests and score
requests are independent, and a clone preserves both requests.
The pinned scikit-learn `Pipeline.score` rejects its implicit
`sample_weight=None` when the final estimator requests a weight alias or
doesn't accept weights. For those cases the parity check uses the pinned
metadata router and terminal scorer with the supplied keys.

Use `copy_metadata: Dict[String, Bool]` to route transform copy requests
during optional-target scoring. Each key follows the prefix's
`set_transform_request(copy=...)` setting, including prefixes inside nested
pipelines. The outer call borrows the query immutably, so a first transform
that needs to mutate its input gets an independent dense copy. Later
transforms can reuse pipeline-owned intermediates. All metadata keys are
validated before the first transform.

```mojo
_ = pipe.transformer.set_transform_request(copy=String("scale_copy"))
var score = pipe.score(
    X_query,
    metadata={"validation_weight": weights.view()},
    copy_metadata={"scale_copy": False},
)
```

Use `copy_metadata` by itself for unweighted scoring, including KernelDensity,
or combine it with the explicit `sample_weight` keyword where supported. Mojo
uses separate typed dictionaries for Boolean flags and array weights.

A concrete final-step method beyond these traits is accessible on
`pipe.estimator`, with input already transformed by the caller.
Configuration-dependent methods retain final-step validation.

The [native scoring contract](../../tests/pipeline/test_pipeline_cluster_score.mojo)
covers both dtypes, strided weights, invalid shapes, unfitted estimators,
copy and weight requests, input preservation and clone behavior.
After assembling `builds/deps`, run the scoped comparison with locked Mojo
and Python from a scikit-learn build of the pinned checkout.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/pipeline -I tests/compose/support \
    tests/pipeline/test_pipeline_cluster_score.mojo -o builds/pipeline_cluster_score
python tests/pipeline/cluster_score_parity.py builds/pipeline_cluster_score
```

The [prediction contract](../../tests/pipeline/test_pipeline_optional_predict.mojo)
checks copy dispatch, strided query preservation, clone behavior and invalid
metadata. The [prediction comparison](../../tests/pipeline/optional_predict_parity.py)
checks direct and nested KMeans labels against the pinned reference in both
dtypes.

`predict_proba` and `predict_log_proba` require the final step's
`ProbabilityPredictor` and `LogProbabilityPredictor` traits, respectively.
Both methods accept `metadata=Dict[String, Bool]` when the pipeline has a
prefix that routes transform copy requests, including inside a nested final
pipeline. The public call validates the keys before transforming. When a flag
reaches a mutable first step on a dense Float32 or Float64 array, the step
receives an independent workspace, preserving the caller's input. Run the
[log-probability comparison](../../tests/pipeline/optional_log_probability_parity.py)
with the compiled `tests/pipeline/test_pipeline_probability.mojo` binary to
check direct and nested dispatch against the pinned scikit-learn Pipeline.

For example, `make_pipeline(StandardScaler(), GaussianMixture(n_components=2))`
exposes `predict_proba`. Its columns follow the fitted mixture's component
order and retain the mixture's Float32 or Float64 output dtype. The
[mixture parity check](../../tests/pipeline/mixture_probability_parity.py)
exercises both dtypes, including routed probability calls, nested pipelines,
and refits.

### Training-only transformation

An unsupervised final step can provide `FitTransformer` independently of
`TransformerMixin`. For example, `make_pipeline(StandardScaler(), ClassicalMDS())`
supports `fit` and `fit_transform` on the training data. Its training embedding
keeps the final estimator's Float64 output type for either supported input
dtype. The pipeline exposes `transform` only when the final step implements
`TransformerMixin`, and `inverse_transform` when both steps implement
`InverseTransformer`. A training-only pipeline can be the final step of
another unsupervised pipeline. Steps before the final one must transform
new inputs.

The [embedding parity check](../../tests/pipeline/embedding_parity.py)
compares training, cloning and refitting against pinned scikit-learn.

### Outlier training labels

```mojo
from moxie.neighbors import LocalOutlierFactor
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

var outliers = make_pipeline(StandardScaler(), LocalOutlierFactor(n_neighbors=2))
var labels = outliers.fit_predict(X)
```

LocalOutlierFactor uses its training-neighbor scores and returns a rank-one
array of `+1` and `-1` in its configured Float32 or Float64 dtype. With
`novelty=True`, the typed method raises an AttributeError-style error when
the final step runs. This occurs after fitting the prefix. Python checks
availability before fitting either step. OneClassSVM also implements
`FitPredictor` and returns rank-one Int64 labels. Pipeline uses the
`fit_predict(X, y=None)` trait signature. The concrete OneClassSVM method
also accepts sample weights and provides overloads for Float32 input and
custom kernel providers.

The [outlier parity check](../../tests/pipeline/outlier_parity.py) compares
training labels, LOF refits, routed novelty-mode decisions, and nested
OneClassSVM query predictions against the pinned reference. Labels compare
exactly. LOF training scores and decision values allow absolute tolerances of
`2e-6` for Float32 and `1e-12` for Float64 to account for rounding in scaling
and nearest-neighbor distances.

With the locked Mojo toolchain active, run the focused check from the root:

```sh
python shared/assembly/tools/assemble_family.py --consumer "$PWD" \
  --lock "$PWD/DEPENDENCIES.json" --output "$PWD/builds/deps"
mkdir -p builds/tests/pipeline
mojo build -O3 --fp-mode=contract=off -I builds/deps -I tests/pipeline \
  -I tests/compose/support tests/pipeline/test_pipeline_outliers.mojo \
  -o builds/tests/pipeline/test_pipeline_outliers
python tests/pipeline/outlier_parity.py
```

Use Python with scikit-learn built from the revision recorded in
[interfaces](../interfaces.md).

### Clustering and density validation

The [parity check](../../tests/pipeline/unsupervised_parity.py) compares Float32
DBSCAN labels, Float64 nested KMeans labels and distances, KDE log densities
and their sum, and LocalOutlierFactor novelty predictions and scores against
the pinned reference. Labels and predictions compare exactly. Distances and
scores use an absolute tolerance of `1e-12` for floating-point rounding.
The check also exercises nested scaler weight aliases before DBSCAN in
Float32 and Float64. It compares weighted and unweighted
refit labels exactly and allows absolute errors of `2e-7` and `1e-12` in
the learned scaler means to account for rounding in the prefix transforms.
It also compares DBSCAN labels exactly with both copy flags routed to a
frozen scaler in Float32 and Float64.
The same check compares routed KMeans and MiniBatchKMeans training in both
dtypes. It checks labels exactly and allows absolute errors of `2e-6` and
`1e-12` for centers and distances to account for floating-point rounding.
Run the script with Python from an environment where scikit-learn is built
from the pinned checkout, after building `test_pipeline_cluster.mojo` and
`test_pipeline_density.mojo` into `builds/tests/pipeline/`.
Use `--cluster-only` to run the clustering comparisons with just
`test_pipeline_cluster.mojo`.

Build the weighted KDE driver with the assembled dependencies and run its
comparison using Python with the pinned sklearn build.

```bash
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/pipeline \
  -I tests/compose/support tests/pipeline/test_pipeline_density_weights.mojo \
  -o builds/tests/pipeline/test_pipeline_density_weights
python tests/pipeline/density_weights_parity.py
```

The comparison uses absolute tolerances of 5e-6 for Float32 inputs, which
round intermediate scaled features, and 1e-12 for Float64 inputs. KDE log
densities are Float64 in both cases.

## Current boundary

This implementation exposes fit, final-step weighted fit, fit sample-weight
routing, conditional `fit_predict` with sample weights for prefixes and the
final step and with copy routing for prefixes, predict, conditional transforms,
final-step output selection and score, per-sample scores, decision and probability methods,
ordered class labels, feature names, input feature counts, configuration,
typed step access, a typed `named_steps()` view, read-only slicing, length,
cloning and the two factories. The following sklearn Pipeline
API is **deferred** (absent from the typed API, so use fails at compile time):

- constructor options `memory`, `verbose` and `transform_input`;
- arbitrary fit parameters beyond terminal sample weights, metadata routing
  beyond the documented requests, callbacks, and `feature_names_in_`.

[Dense FeatureUnion](feature-union.md) is implemented and can be a Pipeline
prefix. Sparse execution remains deferred. This is not full sklearn parity.

## Validation and reuse

Run `pixi run test` and `pixi run parity`. The test task builds all modules and
runs the inherited contracts, two isolated consumers, sequential execution and
real-estimator integration, plus negative capability/type and ownership checks.
The integration consumes the implemented `moxie.dummy.DummyRegressor` from Moxie's own sources, in Float32 and Float64. Its copy transformer is a
named test fixture, not an implemented preprocessing estimator. Scalar probes
separately establish order-sensitive behavior that DummyRegressor cannot test.

Parity executes Pipeline and DummyRegressor from the local scikit-learn revision
recorded in [interfaces](../interfaces.md); the locked sklearn wheel supplies supporting utilities
and base classes. Seven sequential cases cover dispatch, nesting, clone/refit and
failure behavior. Dense tests cover mean, median, clone independence and refit in
both dtypes. Small integer fixtures and their means/medians are exactly
representable, so equality is exact. This evidence does not certify arbitrary
estimators, numerical edge cases, or all sklearn pipeline behavior.
`builds/pipeline-parity.json` records source hashes and comparison results.

Moxie owns the pipeline facade, execution engines, and plumbing. Its
`DEPENDENCIES.json` assembles one namespace from current local sources; building
Moxie no longer requires the `moxie-pipeline` checkout. See
[composition contracts](plumbing.md) for extension and validation details.
