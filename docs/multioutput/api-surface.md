# Native multioutput API

Import the four estimators from `moxie.multioutput`. Supply a component that
implements `SupervisedEstimator` and `Predictor`; optional methods depend on
its capability traits.

```mojo
from moxie.multioutput import MultiOutputRegressor, ClassifierChain

# base_regressor consumes Float64 feature matrices and target vectors.
var model = MultiOutputRegressor(base_regressor^)
model.fit(X, Y)
var predictions = model.predict(X_test)
var score = model.score(X_test, Y_test)

# Classifier components consume Int64 target vectors by default.
var chain = ClassifierChain(base_classifier^, order=List[Int]([1, 0]))
chain.fit(X, labels)
var labels_predicted = chain.predict(X_test)
```

`X` has shape `(samples, features)` and `Y` has shape `(samples, outputs)`,
including a single output. `predict` returns `(samples, outputs)`.
Use explicit type parameters `[Component, dtype, label]` for other numeric
feature/target dtypes. Regression targets default to the feature dtype;
classification targets default to Int64.

Use `MultiOutputClassifier[Component, string_labels=True]` with native string
labels. Fit and score take a rank-two `StringTarget` with row-major values.
Prediction returns the same container, and `classes_` holds one
`List[String]` per output. Components take a rank-one `StringTarget`,
`List[String]`, or Dummy's tagged `List[Label]`. For incremental components,
pass the complete class lists as `List[List[String]]` on the first update.

```mojo
from moxie.dummy import DummyClassifier
from moxie.multioutput import MultiOutputClassifier, StringTarget

var labels = StringTarget(["blue", "low", "red", "high"], 2, 2)
var model = MultiOutputClassifier[DummyClassifier[], string_labels=True](DummyClassifier())
_ = model.fit(X, labels)  # X has two rows
var prediction = model.predict(X)
```

All four wrappers accept a [`ColumnTable`](../compose/named-columns.md)
whose matrix dtype matches the wrapper's input dtype. Pass it to `fit`
and to prediction, score, and response methods. The two independent
wrappers also accept it for `partial_fit` when their components support
incremental updates. Columns added with `add_numeric` may use Float32,
Float64, Int64 or Bool. Mixed numeric tables are gathered in schema order
into the wrapper's floating-point dtype. Boolean values become zero or
one, and integer or Float64 values can round when converted. Text and
categorical storage raise an error.

```mojo
from moxie.compose import ColumnTable

var train = ColumnTable(X, List[String](["height", "width"]))
train.add_numeric("count", counts)
_ = model.fit(train, Y)
var test = ColumnTable(X_test, List[String](["height", "width"]))
test.add_numeric("count", test_counts)
var predictions = model.predict(test)
```

`feature_names_in_` is an owned `Optional[List[String]]`. An ordinary fit
replaces the names, and a successful array fit clears them. The first
`partial_fit` fixes the name state for later batches. A named call checks
the exact column names and order when the wrapper has fitted names. Array
calls remain positional and emit no feature-name warning. The wrapper owns
the names and passes numeric matrices to component calls, including when
chains add response columns. The shared estimator input type remains
`NDArray` for generic composition.

Both chains also accept a compile-time `feature_dtype` parameter for the
features and response columns passed to each component. It defaults to the
chain's input dtype. For Float32 inputs and a Float64 component, use
`ClassifierChain[Component, DType.float32, feature_dtype=DType.float64](component)`.
For a regression component that expects Float64 features and targets, use
`RegressorChain[Component, DType.float32, DType.float64, feature_dtype=DType.float64](component)`.
The third parameter still selects the target and prediction dtype. A custom
`ChainSplitter` or `ChainResponses` provider receives the augmented matrix
in `feature_dtype`. A `ChainResponses` provider also returns its response
vector in that dtype.

`fit`, `partial_fit` and `set_params` mutate in place and return a mutable borrow of the wrapper, supporting
`model.fit(X, Y).predict(X)`. `get_params(deep=True)`
returns a typed record containing the component's parameter record. Edit that
record and pass it to `set_params`. `clone(model)` recursively clones component
configuration into an unfitted wrapper. A successful ordinary fit replaces all
fitted components; a failed ordinary fit leaves the prior model intact.

Independent estimators use `n_jobs` for `fit` and `partial_fit`. `None` and `1`
use the calling thread. Positive values cap the number of MAX CPU workers,
and negative values count back from the logical core count, with `-1` using
all cores. The worker count stays between one and the output count. `0`
raises. Components trained concurrently must support independent fits with
shared, read-only inputs. Inference traverses the components serially.
An independent wrapper's `predict` and `score` still reject `n_jobs=0`
if the option was changed after fit. `MultiOutputClassifier.predict_proba`
does not use this option.

`partial_fit` exists only when the component has the appropriate incremental
trait. A classifier's first incremental fit requires
one complete class vector per output. Numeric classifiers take
`List[NDArray[label]]` and string classifiers take `List[List[String]]`.
A successful first incremental fit publishes all components together.
Subsequent calls update components in place, so a failing call can leave
some components updated. When multiple parallel tasks fail, the wrapper
reports the error from the lowest target-column index.

`MultiOutputRegressor.partial_fit(X, Y, sample_weight=weights)` requires a
`WeightedIncrementalRegressor` component such as `MLPRegressor`.
`MultiOutputClassifier.partial_fit(X, Y, classes=classes, sample_weight=weights)`
requires a `WeightedIncrementalClassifier` component such as `GaussianNB`.
Pass a rank-one Float64 NDArray with one finite weight per sample. The wrapper
shares the vector across outputs and converts it once per batch for Float32
components. Classifier components can also expect `List[Float64]`. Each
component validates its own weight domain. Named `ColumnTable` input follows
the same feature-name rules as unweighted updates. Later calls can omit
`sample_weight` and, for classifiers, `classes`. The direct weight keyword
forwards weights without consulting metadata requests.

With a component that also implements `PartialFitMetadataRequestProvider`,
`MultiOutputRegressor.partial_fit(X, Y, metadata=weights_by_name)` and
`MultiOutputClassifier.partial_fit(X, Y, classes=classes, metadata=weights_by_name)`
accept a `Dict[String, NDArray[DType.float64]]` for both arrays and named
tables. Configure the request on the component, for example with
`MLPRegressor.set_partial_fit_request(sample_weight=True)`. The wrapper reads
its configured component's partial-fit request on each call. `True` consumes
`"sample_weight"`, and a string consumes its alias.
An empty map uses the unweighted update. A lone `"sample_weight"` with an unset
request raises `UnsetMetadataPassedError`. Declined, unrequested, and extra
keys raise a Mojo error before any component updates. This overload explicitly
selects routing in Mojo and accepts class declarations directly with `classes=`.

For a classifier component with `PartialFitClassesRequestProvider`,
`MultiOutputClassifier.partial_fit(X, Y, classes_metadata=classes_by_name)`
routes class declarations from a `Dict[String, List[NDArray[label]]]`. Configure
the component with `classes=True` to consume `"classes"`, or set an alias.
The value contains one complete class vector per target column in target order,
matching the shape of sklearn's explicit `classes=` argument. The wrapper
splits it before calling each component. Pass an optional `metadata=` map in
the same call to route sample weights. The maps have separate types so that
class labels and sample weights retain their dtypes. An empty class map
omits the declaration, which is allowed after initialization. An unset
standard key raises `UnsetMetadataPassedError`. Declined or unexpected keys
raise before any component updates. Both overloads accept dense arrays and
named tables. A typed parent can get an owned snapshot of the configured
classes request with `get_partial_fit_classes_request()` and forward the
resolved per-output declaration using `classes=`.

`fit(X, Y, sample_weight=weights)` requires a component with weighted-fit support.

All four wrappers also accept `fit(X, Y, metadata=weights_by_name)`. For a
component whose fit request comes directly from `FitMetadataRequestProvider`
or `FitScoreMetadataRequestProvider`, pass a
`Dict[String, NDArray[DType.float64]]`. A `True` request accepts
`"sample_weight"`, and an alias accepts that key. A lone standard key
with an unset request raises `UnsetMetadataPassedError`. Declined, unrequested,
and extra keys raise a Mojo error. An empty map uses ordinary unweighted fit.
The direct `sample_weight=` overload passes weights without routing. Chains use
their configured CV for routed fits and pass weights to full-data links only.

A typed parent can discover a wrapper's fit-weight request through
`FitMetadataRequestProvider.get_metadata_routing()` when the component exposes
a fit request and supports weighted fitting. This returns an owned snapshot
of the configured component's request, including its alias, even before fit.
After validating its metadata keys, the parent resolves the weight with
`request.route(metadata)` and calls the wrapper's direct
`fit(X, Y, sample_weight=weights)`. Independent wrappers expose the same
contract for incremental weights through
`PartialFitMetadataRequestProvider.get_partial_fit_request()` when their
component supports weighted updates and exposes a request.
The parent supplies classifier class declarations as a separate typed argument.

When a component implements `FitWeightRouter`, all four wrappers accept
multiple fit aliases in a homogeneous `Dict[String, E.FitMetadataWeight]`,
where `E` is the component type. For a Pipeline with Float32 scaler weights,
pass a `Dict[String, NDArray[DType.float32]]`. The wrapper forwards the values
in the component's declared type.
For example, a classifier Pipeline can request `"scale_weights"` for its scaler
and `"train_weights"` for its final classifier. Each full-data component
receives the same sample-aligned metadata. Dense arrays and `ColumnTable`
inputs support this call. A parent Pipeline can discover the nested requests
and supply its own fit weights alongside the component's aliases when its
route accepts the same weight type. The direct
`sample_weight=` overload follows the component's direct weighted-fit capability.

Both chains forward the dictionary to each fitted full-data link, including
when a splitter is configured. Cross-validation clones used to generate
preceding-link responses fit without metadata, as in scikit-learn.
`ClassifierChain` also supports nested fit weights with `StringTarget`.
A failed routed refit leaves the classifier chain's previous fitted links,
classes, response method, order, and feature names available.

Chain constructors accept `order=None`, `random_state=None`,
`random_order=False`, `verbose=False`, and `cv=None`. `ClassifierChain` also
accepts a `chain_method` string, defaulting to `"predict"`, or a preference
list such as `List[String](["predict_proba", "decision_function", "predict"])`.
At fit time the chain selects the first available response and records its
name in `chain_method_`. It checks both the component's traits and any
configuration-dependent probability setting. For example, with
`SVC(probability=False)`, a list starting with `"predict_proba"` and ending
with `"predict"` selects `"predict"`. An unavailable single method, an empty
list or a list with no available method raises a Mojo `Error`.

For components that implement `moxie.base.ProbabilityAvailability`, both
classifier wrappers expose `has_predict_proba()`. This Mojo query corresponds
to scikit-learn's conditional method visibility. `MultiOutputClassifier`
checks the configured estimator before fitting and every fitted output
afterward. `ClassifierChain` reports availability if the configured estimator
or all fitted links expose probabilities. Inference still requires fitted
components with usable probabilities.

`ClassifierChain` implements `moxie.base.LogProbabilityPredictor` when
its component implements `ProbabilityPredictor`. The chain computes
the logarithm of its positive-class probabilities. Selecting
`chain_method="predict_log_proba"` still requires the component's own
log-probability method. The chain also implements `DecisionFunction` when
the component does. Both methods return Float64 matrices in original
target order and are available through compositions such as Pipeline.

Classifier chain parameters store this setting as `ChainMethod`, a
`Variant[String, List[String]]` from `moxie.multioutput`. Use the estimator's
`Params` type or infer the record from `get_params()`. For a string setting,
`params.chain_method[String]` reads the configured name. Both strings and
lists can be assigned to `params.chain_method`. Cloning and parameter updates
copy the configuration. Fit resolves it for out-of-fold responses and
inference uses the fitted name.

Use keyword `set_params` to replace a chain's component with another of the
same type or update its configuration for future fits. Omitted keywords
keep their values. Wrap nullable settings to distinguish a reset from an
omission. For example, on a chain using native CV:

```mojo
_ = chain.set_params(
    order=Optional[List[Int]](), random_state=Optional[Int](), cv=ChainCV(None),
)
```

This clears the order and seed and returns to teacher forcing. Set a built-in
splitter with `cv=ChainCV(KFold(3))` or pass a replacement of the configured
custom splitter type. For a classifier chain, use
`chain_method=ChainMethod(String("predict_proba"))` to select probabilities.

Use `ClassifierChain[Component, string_labels=True]` with a rank-two
`StringTarget`, including for a single output. Each output's UTF-8 classes
are sorted and encoded as contiguous Int64 class codes. Components fit and
predict these codes using the standard numeric classifier component contract.
Teacher forcing and `chain_method="predict"` use the codes as numeric features.
Binary probability responses use the component's last fitted class when it
implements `ClassifierClasses`. The default is the lexicographically last
label. Custom `ChainSplitter` and `ChainResponses` implementations receive
an Int64 target column of these codes.

`classes_` holds one `List[String]` per link in `order_`. `predict` decodes
the codes into a rank-two `StringTarget` in the original target column order.
`score` computes subset accuracy, with optional sample weights. The pinned
scikit-learn chain uses numeric augmentation and prediction buffers. To
compare a string-label chain with scikit-learn, encode the labels by output,
fit on the codes, and decode predictions.

Use `random_order=True` to request a random permutation in the absence of an
explicit order. A constructor seed starts the same sequence on each fit.
With `random_state=None`, random ordering draws from the
[shared default stream](../../shared/random/docs/random.md).

To share a mutable stream across fits, pass it by mutable borrow at fit time.

```mojo
from moxie._random import RandomState

var stream = RandomState(7)
var chain = ClassifierChain(estimator, random_order=True, cv=2)
_ = chain.fit(X, y, random_state=stream)
_ = chain.fit(X, y, random_state=stream)
```

Each call advances the stream for the permutation. Natural and explicit orders
consume no draws. The fit-time stream takes precedence over a constructor seed
for that call. The constructor configuration stays available to `get_params()`
and `clone`, and callers explicitly pass the stream again to continue it.
This is the Mojo lifetime adaptation of sklearn's constructor-held mutable
`RandomState`. The overload accepts arrays and `ColumnTable`, uses the
configured CV splitter, and accepts an optional owned weight vector for
components that support weighted fit.

`verbose=True` prints sklearn's `[Chain] ... (i of n) Processing order k, total=...`
line after each link is fitted. Set `cv=3`, `cv=KFold(3)`, or
`cv=StratifiedKFold(3)` on either chain constructor. Import the splitters from
`moxie.model_selection`. To reuse explicit train/test indices, pass
`cv=ChainFolds(splits)` with a `List[IndexSplit]`, or materialize a splitter's
cursor with `cv=ChainFolds(splitter.split(n_samples))`. Import `ChainFolds`
from `moxie.multioutput` and `IndexSplit` from `moxie.model_selection`.
`ChainFolds` owns its indices and reuses the same splits for every link that
needs out-of-fold responses. Those responses require the test indices to
cover each sample exactly once.

For folds that depend on the current link, pass a native `ChainSplitter`
to either constructor as `cv=splitter`. Implement `split(X, y)` with the
chain's feature matrix and target vector types, and return a fresh
`moxie.model_selection.SplitCursor`. The splitter sees the augmented
features and original target column for each link preceding the last.
The chain checks that the test indices form a partition and handles fitting
and scattering the held-out responses.

Mojo infers the custom splitter type when calling
`ClassifierChain(component, cv=splitter)`. When specifying types explicitly,
use `[Component, dtype, label, Splitter]`. The resulting parameter record
stores that concrete splitter type, so `set_params` can update its
configuration. Built-in CV options use the default `ChainCV` variant.

The `ChainParams.cv` value is carried by `get_params`,
`set_params`, and `clone`. Native CV accepts Boolean, Int32, Int64, Float32 and
Float64 targets. For Boolean classification, use `label=DType.bool` with a
Boolean-target component such as `GaussianNB[NumericDomain[DType.bool]]`.
Both classifiers preserve the Boolean prediction dtype.
Scikit-learn's `ClassifierChain.predict` returns Float64.
Integer CV uses unshuffled KFold, with stratification for a classifier
component and binary or multiclass targets. With `shuffle=True` and
`random_state=None`, built-in KFold and StratifiedKFold draw from the shared
default stream when generating folds for each link that needs held-out
responses. If chain order also uses the default stream, it draws its
permutation first. An integer splitter seed restarts its sequence for each
link. A mutable stream passed to
`fit(random_state=...)` controls chain order, while the splitter uses its own
seed or the shared default stream.

Read `fit_warnings` on either chain after fit. Built-in stratified CV records
a `UserWarning` when the least frequent class has fewer members than folds.
Native CV records a `RuntimeWarning` for each training fold missing a class
when aligning a probability, log probability or decision response. The list
uses [Moxie's fit warning contract](../interfaces.md#fit-warnings). It starts
empty on construction, clone and model-file load. A successful fit replaces
the list and a failed fit preserves it. Custom response providers can append
records by implementing `cross_val_response_with_warnings`.

A built-in CV option passed to `fit` overrides the configured value for
that call. Use `fit(X, Y, cv=None)` for true preceding targets or
`fit(X, Y, cv=provider)` with a custom `ChainResponses` provider.
The provider returns one out-of-fold
response per original sample. Every link fits on the full data, and only links
preceding the final one request CV responses. When configured CV is combined
with `sample_weight`, the full-data links receive the weights. The out-of-fold
fits use unweighted data, following scikit-learn's chain behavior.

Regression chains always use `predict` responses. The native regression
parameter record also contains `chain_method` for compatibility with the shared
chain configuration, but both ordinary and CV fitting reject values other than
`"predict"`. Scikit-learn exposes this parameter only on classifier chains.

Learned state includes `estimators_`, `n_features_in_`, classifier `classes_`,
and chain `order_` and `chain_method_`. `n_features_in_` is an `Optional[Int]`;
`None` denotes an unfitted model. Chain class vectors are in chain order.
Independent class vectors are in original output order.

Chain components must use the observed label domain for each link.
`ClassifierClasses` exposes the fitted order within that domain. Components
without the trait use sorted observed labels. Independent incremental
classifiers without the trait use the supplied class vectors.

`MultiOutputClassifier.score` computes exact row matches and rejects sample
weights. Classifier chains accept weighted subset accuracy. Regression scores
use uniform-average R2, force finite scores for constant targets, and return NaN
with fewer than two samples. Native errors use descriptive Mojo `Error` values.

See [scope](scope.md) for unsupported inputs and configuration options.

`IndependentParams` and `ChainParams` are public typed records in
`moxie.multioutput`. `ChainCV` is the native splitter configuration type.
Capability contracts are also available in `moxie._multioutput_contracts`.
The `ChainResponses` protocol can also be imported from `moxie._multioutput`.

The weighted `fit` overload is available only for components implementing
`WeightedSupervisedEstimator`. Tested production components are `DummyRegressor`,
`Ridge` and `RandomForestRegressor` (regression, independent and chained) and
`RidgeClassifier`, `LogisticRegression` and `RandomForestClassifier`
(classification; forests use `[Forest, DType.float32, DType.float64]`).
`LogisticRegression()` supplies the default Float64 features and Int64 labels
and supports both independent probabilities and chain probability responses.
The wrappers also accept `DecisionTreeClassifier` and
`KNeighborsClassifier` with numeric NDArray targets. Each fitted link has one
target, so the wrapper takes the sole matrix from the component's probability
list. Use Float32 features for trees and the chosen component dtype for
neighbors. Both classifier wrappers accept single-target components whose targets
and predictions use numeric lists. The default Int64 wrapper labels work with
`GaussianNB()` and `LinearDiscriminantAnalysis()`, which use `List[Int]`.
A component using `List[Float64]` labels requires the explicit wrapper label
dtype `DType.float64`. Fits, native CV folds, and incremental class declarations
use the component's native representation. Wrapper targets, predictions and
`classes_` remain NDArrays. The wrappers convert Float64 NDArray weights to the
`List[Float64]` that GaussianNB consumes.

`DummyClassifier()` uses tagged `Label` values internally. Either wrapper
accepts it with Int64, Float32 or Float64 targets. With a constant strategy,
use an integer `Label` for Int64 targets or a floating-point `Label` for
floating-point targets. `SVC[Int]()` works with the default Int64 wrapper
labels and Float64 features.

Independent wrappers fit and expose their components in target-column order.
When a component implements `ClassifierClasses`, `MultiOutputClassifier`
uses its fitted class vector in probability-column order. This also preserves
classes declared by the component that were absent from the training targets.
For other components, the wrapper derives sorted classes from the targets
or the complete vectors passed to the first `partial_fit`.
Moxie also records `classes_` after the first `partial_fit`.

Wrappers are `Copyable` when their component is `Copyable`. A fitted copy owns
separate component state under that component's copy contract. A wrapper clone
starts unfitted. The ordinary fit, predict and score methods support move-only
components.

### Component-specific fit parameters

For independent estimators and chains, a component can implement
`MultiOutputFitParameters` from `moxie.multioutput`. It declares a
`FitParams` type and implements `fit_with_params(mut self, X, y, fit_params)`
alongside its ordinary `fit(X, y)`. Pass the component's record as
`model.fit(X, y, fit_params=options)` with a numeric matrix or `ColumnTable`.
The record can contain fields of different types, such as a sample weight
vector and a Boolean flag. It must support automatic destruction and can
be move-only.

Each fresh clone receives its own target column and borrows the same record
for the duration of its fit. Components validate their record and must allow
concurrent reads when `n_jobs` enables multiple workers. Put all component
arguments for that call, including any component-specific weights, in the
record. Scikit-learn accepts component fit keywords, and its
`ClassifierChain` requires metadata routing to be enabled for those keywords.

Chains also accept the record with a configured `cv`. Each full-data link
receives it during fit. Out-of-fold clones call the component's ordinary
`fit(X, y)`, matching scikit-learn's chain behavior. Set the splitter on the
chain constructor or through `set_params` when using `fit_params=`.

### Component-specific fit metadata

All four wrappers accept `fit(X, Y, fit_metadata=metadata)` for a dense
matrix or a `ColumnTable` when the component implements
`MultiOutputFitMetadata` from `moxie.multioutput`. The component declares
a movable `FitMetadata` record and implements
`route_fit_metadata(self, metadata) -> Self.FitParams`. The returned fit
record can be move-only and must support automatic destruction.

The wrapper resolves metadata once on its configured component before
fitting. The resolver validates caller keys and resolves the component's
requests, including aliases. It can use `MetadataRequest[key].route` with
typed dictionaries stored in the record. The wrapper then borrows the
resolved arguments for each independent output or full-data chain link.
Chain CV folds still use ordinary fit. A routing error preserves the
previous fit and its feature names.

This overload adapts scikit-learn's routed fit keywords to a
component-defined Mojo record. The component decides how to represent
heterogeneous caller values and how to resolve absent fields.

A generic parent can constrain its child to `MultiOutputFitMetadata`.
Each wrapper implements the trait when its component does, using the
component's record types. Call `child.route_fit_metadata(metadata)`
before fitting, then pass the resulting record to
`child.fit_with_params(X, Y, params)`. The latter borrows the already
resolved record and accepts the child's native dense input. A parent that
already has a resolved record can use `MultiOutputFitParameters` alone.

### Component-specific incremental parameters

Both independent wrappers also accept
`partial_fit(X, Y, partial_fit_params=options)` for dense matrices and
`ColumnTable` inputs. Components opt in with
`MultiOutputRegressorPartialFitParameters` or
`MultiOutputClassifierPartialFitParameters` from `moxie.multioutput`.
Each component defines a movable `PartialFitParams` record that supports
automatic destruction and implements
`partial_fit_with_params(mut self, X, y, partial_fit_params)`. Classifier
components take an additional `classes: Optional[Self.Classes]` argument
before the record. Pass `classes=` to the wrapper on its first classifier
update as usual.

The wrapper borrows the same read-only record for every component and gives
each component its own target column and, when supplied, class vector. This
keyword is the Mojo adaptation of sklearn's incremental keyword arguments.
It selects direct forwarding without request lookup. To use weights in this
overload, include them in the component's record and validate them in the
component. The standalone weight and metadata overloads remain available.

### Component-specific incremental metadata

Both independent wrappers accept
`partial_fit(X, Y, partial_fit_metadata=metadata)` for dense matrices and
`ColumnTable` inputs. A component implements
`MultiOutputRegressorPartialFitMetadata` or
`MultiOutputClassifierPartialFitMetadata` from `moxie.multioutput`.
It defines a movable `PartialFitMetadata` record and implements
`route_partial_fit_metadata(self, metadata) -> Self.PartialFitParams`.
The resolved parameters can be move-only and must support automatic
destruction.

This API adapts scikit-learn's routed incremental keywords to a typed Mojo
record. The resolver runs once on the configured component and validates
caller keys before any output updates. It can use `MetadataRequest[key].route`
with typed dictionaries to resolve aliases and handle absent values.
Each update borrows the resolved parameters and receives its own target
column. For classifier updates, supply class vectors with `classes=`.
To route weights with other metadata, include the weight in the component's
record and validate it in the resolver.

Generic parents can use these same traits with `MultiOutputRegressor` and
`MultiOutputClassifier` when the wrapped component implements them. The
parent calls `child.route_partial_fit_metadata(metadata)` before updating,
then passes the resolved record to `child.partial_fit_with_params(X, Y, params)`
for regression or `child.partial_fit_with_params(X, Y, classes, params)`
for classification. The update borrows the record without resolving it again.
An unfitted classifier requires one class vector per output and accepts
`None` on subsequent batches.
