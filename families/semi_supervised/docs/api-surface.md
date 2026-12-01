# Dense estimator API

Import `LabelPropagation`, `LabelSpreading`, `SelfTrainingClassifier`, and
the classifier adapters from `moxie.semi_supervised`. Learning and inference
are pure Mojo. The oracle is scikit-learn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`.

## Graph estimators

```mojo
from numojo import zeros, Shape
from moxie.semi_supervised import LabelPropagation

var X = zeros[DType.float64](Shape(3, 1))
X.unsafe_set(1, 1)
X.unsafe_set(2, 0.9)
var labels = List[Int]([0, 1, -1])
var model = LabelPropagation(gamma=2)
model.fit(X, labels)
var predictions = model.predict(X)
var probabilities = model.predict_proba(X)
```

Features are rank-two Float32 or Float64 NuMojo arrays. Use
`LabelPropagation[DType.float32]` or `LabelSpreading[DType.float32]` for Float32.
Distributions and probabilities are Float64, with columns in sorted `classes_`
order. `-1` is the integer unlabeled sentinel; other negative integers are labels.
Use explicitly typed target lists to avoid ambiguity between tagged and integer
fit overloads.

Constructor defaults follow sklearn: `kernel="rbf"`, `gamma=20`,
`n_neighbors=7`, `tol=0.001`, `n_jobs=None`; `max_iter=1000` for propagation and
`max_iter=30`, `alpha=0.2` for spreading. The implementations are specializations
of one native `GraphClassifier`. Its typed parameter record includes `alpha` for
both variants; propagation does not use alpha. RBF execution is serial and
`n_jobs` is retained as configuration, as it has no effect on this reference path.

Both expose `fit`, `predict`, `predict_proba`, weighted accuracy `score`,
`get_params`, `set_params`, `__sklearn_clone__`, and `__sklearn_is_fitted__`.
Updates use typed parameter records or named keyword arguments. `fit` and
`set_params` return a mutable borrow of the estimator for fluent chaining,
following the current Moxie contract. Clone contains configuration
only. Learned attributes are `X_`, `classes_`, `label_distributions_`,
`transduction_`, `n_features_in_`, `feature_names_in_`, and `n_iter_`. `X_` is
an independent copy, including when the input is strided.
`get_classes()` returns an owned list in probability-column order and raises
before fitting. Pipelines ending in a graph estimator expose the same list
through the shared `ClassifierClasses` trait.

Pass `ColumnTable(X, names)` from `moxie.compose` to `fit`, `predict`,
`predict_proba`, or `score` with named features. The table dtype must match the
graph estimator dtype. Added Float32, Float64, Int64, and Bool columns are
materialized in schema order and cast to the table dtype. Text and categorical
columns require preprocessing. `feature_names_in_` is an owned
`Optional[List[String]]`. Named queries must match the fitted names in order.
A successful positional refit clears the names, and configuration clones start
with `None`. Switching between named and positional calls is allowed without
emitting scikit-learn's feature-name warning. The shared composition traits
use positional arrays.

Weighted `score` requires one finite weight per sample and a nonzero total
weight. Negative weights are accepted, matching sklearn's accuracy calculation.
Use `set_score_request(sample_weight=True)` to accept weights from a parent
or pass an alias such as `"validation_weights"`. A pipeline ending in either
graph estimator can pass `metadata={"validation_weights": weights.copy()}` to
`score`, where `weights` is a `List[Float64]`. The typed dictionary enables
routing for that call. Direct `score(X, y, sample_weight=weights.copy())` works
independently of the request. `get_metadata_routing()` returns an owned request
snapshot with an unset fit request. The score request survives configuration
cloning and refitting.

`converged_` records whether the convergence test succeeded. Reaching the
iteration limit records a `ConvergenceWarning` in `fit_warnings`. Learned
fields have empty initial values. Inference checks fitted state before using
them. A failure during graph fitting invalidates inference. If table conversion
fails before fitting begins, the previous fitted state stays usable.

For string labels, select the label type explicitly:

```mojo
from moxie.semi_supervised._affinity import RBFAffinity
var model = LabelPropagation[DType.float64, RBFAffinity[DType.float64], String]()
var y: List[Optional[String]] = [String("cat"), None, String("dog")]
model.fit(X, y)
```

`None` marks missing string labels; the string `"-1"` is an ordinary class.

A callable is a `DenseAffinity & Copyable & Deinitable` provider with
`Input = NDArray[dtype]`. Instantiate `LabelSpreading[dtype, Provider]` with
`kernel="callable", affinity=provider`. It returns an owned Float64 matrix with
training rows and query columns. Shape is checked. Asymmetric affinities retain
their orientation; spreading uses column degrees excluding the diagonal. Provider
copy semantics must preserve independently owned constructor configuration.

## Self-training

```mojo
from moxie._nb_gaussian import GaussianNB
from moxie.semi_supervised import SelfTrainingClassifier, GaussianNBAdapter

var base = GaussianNBAdapter(GaussianNB())
var model = SelfTrainingClassifier(base^, threshold=0.75)
model.fit(X, labels)
var probabilities = model.predict_proba(X)
```

Pass an explicit estimator adapter. The wrapper infers Float32 or Float64
features from the adapter's input type. You can also specify the matching
dtype as the second type parameter. The missing-estimator default raises at fit.

Named inputs follow the graph estimators' `ColumnTable` and feature-name
rules. The table dtype must match the adapter input. The wrapper passes
positional arrays to the base estimator during pseudo-labeling, final fit,
and inference.

Defaults are `threshold=0.75`, `criterion="threshold"`, `k_best=10`,
`max_iter=10`, and `verbose=False`. `max_iter=None` continues until all samples
are labeled or an iteration adds none. Zero iterations still fit the estimator
on the labeled rows. Threshold selection requires confidence strictly greater
than the cutoff. With Float32 probabilities, self-training rounds the cutoff
to Float32 for the comparison, including when it wraps another self-training
classifier through the native adapter. The configured threshold and the
public probability matrix use Float64.
When equal-confidence candidates straddle the k-best cutoff, Moxie selects the
earliest rows in the original input. This makes tie selection deterministic for
a fixed row order. Scikit-learn uses NumPy's unstable partition, which can
select different rows at the cutoff. Different selections can change
`labeled_iter_` and affect later fits and pseudo-labels.

`estimator_` is an optional, separately cloned adapter. `classes_` preserves its
probability-column order. After fit, `get_classes()` returns an owned copy
in the estimator's target representation, so string classes are present entries
in a `List[Optional[String]]`. The method is available with every adapter.
Predicting and scoring adapters also expose it through the shared
`ClassifierClasses` trait for typed parents such as pipelines.
`transduction_` is `List[Optional[Label]]`, including for integer labels, with
`None` for samples still unlabeled. `labeled_iter_`,
`n_iter_`, `termination_condition_`, and `n_features_in_` follow sklearn semantics.
Termination strings are `no_change`, `max_iter`, and `all_labeled`, with the
reference's precedence when conditions coincide.

Self-training records a `UserWarning` when every sample already has a label or
when `criterion="k_best"` and `k_best` exceeds the unlabeled sample count.
Read the `category` and `message` fields of each `FitWarning` in the estimator's
`fit_warnings` list. The list records the latest successful fit in occurrence
order. Failed fits preserve that record, fitted copies own their lists, and
unfitted clones start empty. An adapted estimator's own diagnostics remain
on that estimator. `verbose=True` still prints self-training progress.

Adapters implement `ProbabilisticEstimatorAdapter` from `_contracts`.
`PredictingEstimatorAdapter`, `LogProbabilityEstimatorAdapter`, and
`DecisionEstimatorAdapter` from `_self_training` enable the corresponding
methods. `ScoringEstimatorAdapter` enables delegated scoring.
`DirectScoreWeightEstimatorAdapter` enables explicit `sample_weight` arguments.
Score metadata routing requires `ScoreWeightEstimatorAdapter` and the base's
score request. Capability-specific methods require the corresponding adapter
trait at compile time. Prediction follows the base estimator's prediction rule.
Self-training checks probability rows and columns and uses the supplied values
directly. Training probabilities must be finite and in `[0,1]`.
Before calling `predict_proba`, self-training checks availability on the fitted
adapter. A base can expose probabilities only after fitting. If the fitted
adapter reports that probabilities are unavailable, pseudo-labeling and
`predict_proba` raise a Mojo `Error`. Fit can still succeed without probabilities
when it runs zero pseudo-labeling iterations.
Self-training also checks the fitted adapter before delegating
`predict_log_proba` and raises a Mojo `Error` if that method is unavailable.

`GaussianNBAdapter[dtype]` selects the feature and GaussianNB state dtype. It
supports prediction, probabilities, log probabilities, and scoring.
`GraphClassifierAdapter(graph)` accepts a `LabelPropagation` or
`LabelSpreading` instance, including one configured with a typed
`DenseAffinity` provider. The adapter infers the provider type from the graph
and retains its configuration when self-training clones the base.

```mojo
from moxie.linear_model import LogisticRegression
from moxie.semi_supervised import LogisticRegressionAdapter, SelfTrainingClassifier

var base = LogisticRegressionAdapter(LogisticRegression(C=1.7))
var model = SelfTrainingClassifier[type_of(base)](base^)
_ = model.fit(X, labels)
```

`LogisticRegressionAdapter` accepts the native dense L-BFGS classifier with
`int64` labels. It converts `List[Int]` to a rank-one target array and returns
class labels and predictions as owned `List[Int]` values. Binary and multiclass
prediction, probabilities, log probabilities, decision values, and scoring
delegate to logistic regression. Probabilities and decision values use the
self-training Float64 output contract, with the binary decision vector and
multiclass decision matrix following the underlying classifier. For Float32
features, wrap `LogisticRegression[DType.float32]()`.

`CalibratedClassifierAdapter` accepts a native
`CalibratedClassifierCV` whose base implements `CalibrationEstimator`. It
delegates prediction, probabilities, and scoring, and accepts Float64 features and
`List[Int]` targets, preserving the calibrated classifier's class order.
Labels must be in the closed interval `[-(2^53 - 1), 2^53 - 1]` because
calibration represents labels as Float64. As with other integer adapters,
`-1` in a self-training target list means unlabeled.

Use calibration's built-in SVC adapter to read the fitted class order. The
default SVC uses Float64 class labels internally. The self-training adapter
converts the integral class labels back to `List[Int]`.

```mojo
from moxie.calibration import CalibratedClassifierCV, adapt_classifier
from moxie.semi_supervised import CalibratedClassifierAdapter, SelfTrainingClassifier
from moxie.svm import SVC

# In a raising function with Float64 X and List[Int] labels:
var svc = SVC(gamma=0.5, random_state=42)
var calibrated = CalibratedClassifierCV(adapt_classifier(svc^))
var adapter = CalibratedClassifierAdapter(calibrated^)
var model = SelfTrainingClassifier(adapter^)
_ = model.fit(X, labels)
```

To use SVC's built-in probabilities, wrap a native SVC directly:

```mojo
from moxie.semi_supervised import SVCAdapter, SelfTrainingClassifier
from moxie.svm import SVC

var base = SVCAdapter(SVC[Int](probability=True, random_state=42))
var model = SelfTrainingClassifier[type_of(base)](base^)
_ = model.fit(X, labels)
```

`SVCAdapter` delegates prediction, probability, log probability, decision
values, and scoring to SVC. It returns classes in SVC's probability-column
order and keeps labels in their native type. Integer targets accept the `-1`
sentinel. String labels use `SVC[String]` and `List[Optional[String]]`, with
`None` for unlabeled rows. For Float32 features, use
`SVCAdapter[Int, DType.float32]`. Native SVC widens those features to Float64.
Use `SVCAdapter` for built-in feature kernels. Precomputed Gram matrices
require slicing both axes during pseudo-labeling and are unsupported.
SVC requires `probability=True` when self-training runs
a pseudo-labeling iteration or when a caller requests probabilities.
`has_predict_proba()` reports whether the current base supports probabilities.
It checks the configured adapter before fit and the fitted adapter after
a successful fit. A configuration change takes effect for this query after
refitting, or immediately on an unfitted clone. A pipeline ending in
self-training exposes the same query.

For a callable kernel, pass a native SVC and a provider to
`CallableSVCAdapter`.

```mojo
from moxie.semi_supervised import CallableSVCAdapter, SelfTrainingClassifier
from moxie.svm import SVC

# provider implements KernelProvider and Copyable.
var svc = SVC[Int](kernel="callable", probability=True, random_state=42)
var base = CallableSVCAdapter(svc^, provider^)
var model = SelfTrainingClassifier(base^)
```

Implement `KernelProvider` from `moxie.svm._contracts`. Its
`evaluate(query, train)` method returns a dense Float64 matrix with one row
per query and one column per training sample. The adapter copies the provider
with the estimator configuration and SVC evaluates the kernel against the
currently labeled training rows.
To fit with Float32 features, select
`CallableSVCAdapter[Int, Provider, DType.float32]`. SVC widens the inputs
before calling the provider. Labels and scores follow the same contracts as
`SVCAdapter`.

Use `adapt_floating_svc(svc^)` for a built-in kernel or
`adapt_floating_svc(svc^, provider^)` for a callable kernel when SVC has
Float32 or Float64 class labels. The adapter infers the label dtype and
selects `List[Optional[Float32]]` or `List[Optional[Float64]]` for fit and
pipeline scoring. `None` marks unlabeled rows, leaving `-1` available as a
class label. Predictions and the fitted self-training `classes_` keep the
input label dtype. Specify `adapt_floating_svc[dtype=DType.float32]` for
Float32 features. The feature dtype defaults to Float64.

```mojo
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.semi_supervised import SelfTrainingClassifier, adapt_floating_svc
from moxie.svm import SVC

var svc = SVC[Float32](probability=True, random_state=42)
var model = SelfTrainingClassifier(adapt_floating_svc(svc^))
var pipeline = make_pipeline(StandardScaler(), model^)
# X has Float64 features and y is a List[Optional[Float32]].
_ = pipeline.fit(X, y)
```

`get_params` recursively clones estimator configuration into a typed record;
modify that record and pass it to `set_params`. Dynamic `estimator__parameter`
routing is not implemented.

## Composition

Graph estimators conform to `SemiSupervisedClassifier`. They can end a
`moxie.pipeline` pipeline (for example `make_pipeline(StandardScaler(),
LabelSpreading())`), be cloned with `moxie.base.clone`, and be evaluated by
`moxie.model_selection.cross_val_score` through a typed `CVAdapter` and scorer.
`SelfTrainingClassifier` conforms to `SupervisedEstimator`. An adapter that
provides prediction lets it end a pipeline, for example
`make_pipeline(StandardScaler(), SelfTrainingClassifier(GaussianNBAdapter(GaussianNB())))`.
The shared prediction, scoring, probability, log-probability and decision
traits follow the adapter's capabilities. The shared probability traits also
require prediction. Direct `predict_proba` remains available with a
probability-only adapter.

For bases with `Int` labels, the default composition target is `List[Int]`
with `-1` for unlabeled rows. The default also accepts tagged targets for
direct fit, with `-1` still reserved. To use `-1` as a class, choose
`SelfTrainingClassifier[type_of(base), integer_sentinel=False](base^)`.
This selects `List[Optional[Int]]` for fit and pipeline score and keeps
predictions as `List[Int]`. Other label types use `List[Optional[Label]]`.
For tagged targets, use `None` for unlabeled rows during fit and provide a
label for every row during score. Direct scoring also accepts ordinary
lists of true labels. Self-training delegates scoring to its
fitted adapter. `GaussianNBAdapter`, `GraphClassifierAdapter`, and
`ClassifierAdapter` with a base that exposes a typed score-weight request
support direct `sample_weight` and routed `metadata`. Configure the request on
the base classifier before wrapping it. Cloning preserves the request.

```mojo
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.semi_supervised import NumericClassifierAdapter, SelfTrainingClassifier

var base = LinearDiscriminantAnalysis()
_ = base.set_score_request(sample_weight="validation_weights")
var model = SelfTrainingClassifier(NumericClassifierAdapter(base^))
var pipeline = make_pipeline(StandardScaler(), model^)
_ = pipeline.fit(X, y)
# weights is a rank-one Float64 NDArray with one entry per scoring row.
var score = pipeline.score(X_test, y_test, metadata={"validation_weights": weights.view()})
```

Use the same metadata dictionary with direct `model.score` when the model is
fitted directly. Routed scoring uses the base's configured name, and
`sample_weight=` supplies weights directly. The weight array uses the feature
dtype. For classifiers that take `List[Float64]` weights, the adapter converts
the rank-one vector to that list in logical row order, including for strided
inputs. Score-only adapters without the weight contract raise
on supplied weights.

`SVCAdapter`, `CallableSVCAdapter`, and `CalibratedClassifierAdapter` use
the wrapped classifier's `set_score_request` configuration for routed
weights. Set it on the classifier before wrapping it. The SVC adapters
materialize strided Float32 weights before widening them to Float64.
`CalibratedClassifierAdapter` uses Float64 weights and materializes strided
vectors for calibration's linear weight access. Calibration requires
nonnegative weights with a positive finite sum.

`LogisticRegressionAdapter` accepts explicit score weights and configures
routed weights on the adapter. Call
`adapter.set_score_request(sample_weight="validation_weights")` before passing
it to `SelfTrainingClassifier`. The request survives configuration cloning.
Logistic regression reads strided weight vectors in row order. The weight
vector uses the feature dtype.

An integer-target model with a scoring adapter, or a pipeline ending in one,
can use model selection's `DenseSupervisedAdapter` with `List[Int]` targets
and the matching feature dtype. Use the same adapter for `cross_val_score`
and `GridSearchCV`. Search takes a typed parameter callback that can update
`threshold` through `set_params`. The [Iris notebook](../../../notebooks/semi_supervised/plot_semi_supervised_versus_svm_iris.ipynb)
checks Pipeline, explicit KFold scores and threshold search against sklearn.

Use `ClassifierAdapter` for a native classifier that implements
`ClassifierClasses` and `ProbabilityPredictor`, such as logistic regression
or integer-label linear discriminant analysis.

```mojo
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.semi_supervised import ClassifierAdapter, SelfTrainingClassifier

var base = ClassifierAdapter(LinearDiscriminantAnalysis())
var model = SelfTrainingClassifier[type_of(base)](base^)
_ = model.fit(X, List[Int]([3, 7, -1, -1]))
```

The adapter accepts dense Float32 or Float64 features. Its base may use plain or
tagged list targets, rank-one numeric arrays, or rank-one `StringTarget`
targets for string labels. The adapter uses
`get_classes()` to preserve probability-column order. For tagged lists the
adapter passes present labels to fit and score and requires all returned
classes to be present. It returns predictions as a list of labels and widens
Float32 probabilities to Float64, materializing
strided views before conversion. Log probabilities and decision values are
available when the classifier implements the corresponding trait with dense
Float32 or Float64 outputs.
Native probability and log-probability methods can also return a list of dense
Float32 or Float64 matrices. The adapter requires exactly one matrix for
self-training's single target and returns it as a Float64 array. The default
`NumericClassifierAdapter(base, read_classes)` infers the native response
dtype. The `probability_dtype` parameter applies to explicit probability readers.
The adapter uses the base's `ProbabilityAvailability` trait when it calls the
native probability method. An explicit probability reader can supply its own
availability check.
`NumericClassifierAdapter` selects the integer-label specialization.
Use it for pipelines ending in an integer-label `SelfTrainingClassifier`
with the locked Mojo compiler, which can leave the generic label default
unresolved in this composition.
If the compiler also leaves the target representation unresolved, construct
`SelfTrainingClassifier[type_of(base), integer_sentinel=True](base^)`
for a `List[Int]` target with the `-1` sentinel.

Use `adapt_integral_classifier` to preserve the native integral label dtype of
a base that declares `NumericClassifierClasses`, such as a
`LogisticRegression[label_dtype=DType.uint64]`. The adapter supports
rank-one arrays and lists of the declared scalar type. Fit and score a
self-training pipeline with `List[Optional[UInt64]]` for that base.
`None` marks an unlabeled row during fit. With signed labels, `-1` is
available as a class label. Predictions and `classes_` use the base's scalar
type. The base controls which label values it accepts.

If the base exposes classes through a reader returning a rank-one integral
array, use `adapt_integral_classifier(base^, read_classes)`. The reader's
result must match the base's target type and determines the scalar type of
the tagged targets.

```mojo
from moxie.linear_model import LogisticRegression
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.semi_supervised import SelfTrainingClassifier, adapt_integral_classifier

var base = adapt_integral_classifier(LogisticRegression[label_dtype=DType.uint64]())
var model = SelfTrainingClassifier(base^)
var pipeline = make_pipeline(StandardScaler(), model^)
# In a raising function, X uses Float64 features and y is List[Optional[UInt64]].
_ = pipeline.fit(X, y)
```

Use `SelfTrainingClassifier(adapt_floating_classifier(base^))` when the
classifier declares Float32 or Float64 labels through
`NumericClassifierClasses`. The adapter selects the label type and tagged
self-training targets. The base can use plain lists or rank-one arrays.
For a base with rank-one array targets and a typed class reader, use
`adapt_floating_classifier(base^, read_classes)`. The reader's result
determines the label dtype and the adapter selects tagged targets.
For classifiers that expose floating-point targets without a declared
label dtype or an array class reader, specify the label type on
`ClassifierAdapter` and pass `integer_sentinel=False` to
`SelfTrainingClassifier` so the locked compiler can resolve the tagged target type.

Use `List[Optional[Float32]]` or `List[Optional[Float64]]` for fit and
pipeline score. `None` marks an unlabeled row, so `-1` is available as a class
label. Predictions and `classes_` keep the base's label dtype. Label
validation follows the base classifier.

```mojo
from moxie.calibration import CalibratedNumericClassifierCV
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.semi_supervised import SelfTrainingClassifier, adapt_floating_classifier
from moxie.svm import SVC

var base = SVC[Float32](gamma=.5, random_state=42, tol=1e-8)
var calibrated = CalibratedNumericClassifierCV[label_dtype=DType.float32](base^, cv=3)
var adapter = adapt_floating_classifier(calibrated^)
var model = SelfTrainingClassifier(adapter^)
var pipeline = make_pipeline(StandardScaler(), model^)
# X uses Float64 features and y is a List[Optional[Float32]].
_ = pipeline.fit(X, y)
```

The base can also be a pipeline whose final estimator exposes probabilities
and ordered classes, including `LabelPropagation`, `LabelSpreading`,
`GaussianNB`, and a compatible `SelfTrainingClassifier`. For example, this
pipeline scales the currently labeled rows on each fit before training a
GaussianNB with string labels.

```mojo
from moxie.naive_bayes import GaussianNB, StringDomain
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.semi_supervised import ClassifierAdapter, SelfTrainingClassifier

# X has five Float64 feature rows.
var estimator = make_pipeline(StandardScaler(), GaussianNB[StringDomain]())
var base = ClassifierAdapter[type_of(estimator), String](estimator^)
var model = SelfTrainingClassifier(base^)
var y: List[Optional[String]] = [String("z"), String("z"), String("-1"), String("-1"), None]
_ = model.fit(X, y)
```

For a classifier that implements `SupervisedEstimator` and
`ProbabilityPredictor`, you can pass a non-capturing class reader. The reader
returns an owned value in the classifier's target representation and preserves
the fitted probability column order. Self-training retains the reader when it
clones the base. The adapter exposes `score` when the base implements
`SupervisedScorer`. An adapter for a base without scoring can still end a
pipeline and support `predict` and `predict_proba`. Use
`NumericClassifierAdapter` to select `Int` labels in these pipelines with
the locked Mojo compiler. To use an unscored `SelfTrainingClassifier` as the
base of another, pass a class reader that calls the inner model's
`get_classes()`.

```mojo
from moxie.naive_bayes import BernoulliNB
from moxie.semi_supervised import NumericClassifierAdapter, SelfTrainingClassifier

def read_classes(model: BernoulliNB[]) -> List[Int]:
    return model.classes_.copy()

var base = NumericClassifierAdapter(BernoulliNB(), read_classes)
var model = SelfTrainingClassifier[type_of(base)](base^)
_ = model.fit(X, List[Int]([3, 7, -1, -1]))
```

The adapter also accepts a native `predict_proba` that returns a
`List[NDArray[DType.float64]]` with exactly one matrix. This is the native
single-output representation of `KNeighborsClassifier`. Supply a class reader
that selects its sole fitted class vector:

```mojo
from numojo import NDArray
from moxie.neighbors import KNeighborsClassifier
from moxie.semi_supervised import NumericClassifierAdapter, SelfTrainingClassifier

comptime Neighbor = KNeighborsClassifier[Y=NDArray[DType.int64]]

def read_neighbor_classes(model: Neighbor) raises -> Neighbor.Target:
    if len(model.classes_) != 1:
        raise Error("ValueError: expected one fitted class vector")
    return model.classes_[0].copy()

var base = NumericClassifierAdapter[Neighbor](Neighbor(n_neighbors=3), read_neighbor_classes)
var model = SelfTrainingClassifier(base^)
```

Self-training needs feature rows for its labeled subsets. The generic adapter
raises at fit when the base declares precomputed pairwise input, including
KNN with `metric="precomputed"`.

`ClassifierAdapter` infers `Bool` from a native Boolean target array such
as the one used by `GaussianNB[NumericDomain[DType.bool]]` or
`LogisticRegression[label_dtype=DType.bool]`.
Use `adapt_boolean_classifier(base^)` for Boolean lists and tagged lists
when the base exposes ordered classes through `ClassifierClasses` or is another
`SelfTrainingClassifier`. The helper fixes the label type for the locked Mojo
compiler. If a native probability predictor exposes ordered classes separately,
pass `adapt_boolean_classifier(base^, read_classes)`. The reader returns the
base's target type in probability-column order and is retained when cloned.
Fit the wrapper or its pipeline with `List[Optional[Bool]]`, using `None`
for unlabeled rows. `False` and `True` are both ordinary class labels.
Prediction returns `List[Bool]` and
`get_classes()` returns present entries in a `List[Optional[Bool]]`.
The scoped parity runner (`python tools/parity.py --boolean-labels` from
the family directory) compares direct and pipeline fits with pinned scikit-learn.
The oracle uses `0` and `1` for classes and `-1` for unlabeled rows. Boolean
classes, predictions and iteration state match exactly after decoding.
Probability assertions allow 2e-9 absolute error for GaussianNB and graph
propagation, 1e-10 for LDA, and 2e-5 for logistic regression to account for
rounding in the fitted calculations and logistic solver stopping differences.

A native `DecisionTreeClassifier` also returns a list of probability matrices
and a list of fitted class vectors. Use the same single-output class reader
pattern with the tree's target type. For its default Float64 labels or for
`label_dtype=DType.float32`, construct the adapter with
`adapt_floating_classifier(tree^, read_tree_classes)`. This gives the wrapper
`List[Optional[Float64]]` or `List[Optional[Float32]]` fit targets respectively.
Use `NumericClassifierAdapter` for an Int64 tree with the integer sentinel.
Use `adapt_integral_classifier(tree^, read_tree_classes)` for an Int64 tree
with `List[Optional[Int64]]` targets. `None` marks unlabeled rows and `-1`
is a valid class.
The tree's default feature dtype is Float32, so a preceding scaler should be
`StandardScaler[DType.float32]()`. The adapter preserves the tree's Float64
probability and log-probability matrices. Pass `sample_weight=weights` directly
to `score` on the self-training wrapper or its pipeline.

For a native supervised base with probability inference and no `predict`
method, pass both a class reader and a probability reader to
`ClassifierAdapter(estimator, read_classes, read_probabilities)`. Both
readers are non-capturing functions and survive configuration cloning. The
second reader accepts the fitted base and a feature matrix and returns an
owned probability matrix in the class reader's column order. The reader
defaults to Float64. For a Float32 response, set the adapter's compile-time
`probability_dtype` to `DType.float32`, for example
`NumericClassifierAdapter[MyClassifier, DType.float32](base^, read_classes, read_probabilities)`.
The adapter widens the response to Float64 in logical row and column order,
including for strided arrays. Feature dtype still follows the base's input type.
If the reader is conditional, pass `has_predict_proba=check`, where `check`
is a non-capturing function that takes the base estimator and returns `Bool`.
The adapter retains the check when cloned and defaults to reporting that an
explicit reader is available. The self-training wrapper checks the configured
base before fit and the fitted base after a successful fit.
When the adapter supports `predict_log_proba`, the wrapper also exposes
`has_predict_log_proba()`. That query follows the configured or fitted base
independently of an explicit probability reader. For a native classifier with
separate availability rules for the two methods, pass a non-capturing
`has_predict_log_proba=check_log` function to `ClassifierAdapter`. It takes
the base estimator and returns `Bool`. Cloning retains the check.
A nested self-training wrapper preserves that distinction, even if the
inner adapter supplies log probabilities without a `predict` method. In this
case, call `has_predict_log_proba()` and `predict_log_proba(X)` directly on the
wrapper.
The shared `LogProbabilityPredictor` trait also requires `predict`.
Use `fit`, `get_classes`, and `predict_proba` directly on the self-training
wrapper. The shared pipeline prediction interface requires the base to
provide `predict`. To nest self-training with integer sentinel targets, pass
the inner wrapper directly to `NumericClassifierAdapter(inner^)`, then use
that adapter as the outer wrapper's estimator. This also works with a
probability-only inner wrapper. The adapter uses the inner wrapper's class
order, Float64 probabilities, and fitted probability availability. For
tagged integer targets use
`ClassifierAdapter[type_of(inner), Int, tagged_targets=True](inner^)`.

Use `List[Optional[String]]` to fit a string-label self-training wrapper.
`None` denotes an unlabeled row, so the string `"-1"` can be used as a class
label. The adapter can infer `String` from a string target type. Specify
`ClassifierAdapter[Estimator, String]` when Mojo 1.0 leaves the inferred
target type unresolved.

```mojo
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.semi_supervised import ClassifierAdapter, SelfTrainingClassifier

comptime Estimator = LinearDiscriminantAnalysis[DType.float64, String]

def read_classes(estimator: Estimator) -> List[String]:
    return estimator.classes_.copy()

# In a raising function with five Float64 feature rows:
var base = ClassifierAdapter[Estimator, String](Estimator(), read_classes)
var model = SelfTrainingClassifier(base^)
var y: List[Optional[String]] = [String("z"), String("z"), String("-1"), String("-1"), None]
_ = model.fit(X, y)
```

`GaussianNBAdapter`, `GraphClassifierAdapter`, `LogisticRegressionAdapter`,
`CalibratedClassifierAdapter`, `SVCAdapter`, and `CallableSVCAdapter`
support their respective classifier types. Other classifiers can implement the
`ProbabilisticEstimatorAdapter` contract.

## Exclusions

Sparse data, KNN graphs, Python callbacks, Python metadata routing, Python reflection,
serialization, and Python exception classes are not supported.
Errors use descriptive Mojo `Error` messages. There are no fallback distributions
for disconnected samples: fitting preserves zero rows, while prediction divides
by zero with IEEE NaN results, following the reference.

## Dense document pipelines

A three-step pipeline can fit document counts, TF-IDF weights, and a
multiclass self-training classifier together. `CountVectorizer` accepts a
`List[String]` of documents and produces dense Int64 counts by default.
`TfidfTransformer[DType.int64]` turns those counts into a dense Float64 matrix.
Use `-1` for unlabeled entries in the integer target list.

```mojo
from moxie.feature_extraction.text import CountVectorizer, TfidfTransformer
from moxie.linear_model import LogisticRegression
from moxie.pipeline import make_pipeline
from moxie.semi_supervised import LogisticRegressionAdapter, SelfTrainingClassifier

var counts = CountVectorizer(ngram_range=(1, 2), min_df=5, max_df=Float64(0.8))
var tfidf = TfidfTransformer[DType.int64]()
var base = LogisticRegressionAdapter(LogisticRegression(C=30.0, tol=1e-9))
var classifier = SelfTrainingClassifier(base^)
var pipeline = make_pipeline(counts^, tfidf^, classifier^)
# In a raising function, documents is List[String] and labels is List[Int].
_ = pipeline.fit(documents, labels)
```

The document pipeline fixture uses the 20 Newsgroups gallery's vocabulary
settings on a small local corpus with three classes and a document with no
retained terms. It checks vocabulary, classes, predictions, score, pseudo-labels,
iteration counts, termination, cloning, and refitting against pinned scikit-learn.
TF-IDF weights agree within 3e-15 absolute, allowing for rounding in the
logarithm and row normalization. Logistic probabilities use the Float64
tolerance below. This fixture uses LogisticRegression as its base. The gallery's
SGD composition still depends on the linear-model owner's native SGDClassifier.

## Numerical agreement

`python families/semi_supervised/tools/parity.py --neighbors-classifier`
checks a scaled, distance-weighted multiclass KNN pipeline against pinned
sklearn. Class order, predictions, score, pseudo-labels, and iteration state
match exactly. The probability tolerance is 1e-12 absolute for rounding in
feature scaling and distance weights. The fixture also checks clone and refit,
malformed probability lists, and rejection of precomputed distances.

`python families/semi_supervised/tools/parity.py --tree-classifier` checks
Float32 feature pipelines ending in self-training with multiclass decision
trees against pinned sklearn. It covers sentinel Int64 targets and tagged
Int64, Float32, and Float64 targets. The tagged cases decode the oracle's
smallest class as `-1`. The tagged Int64 fixture also uses adjacent classes
at and above `2**53` to check that class identities survive the adapter.
The fixtures check exact classes, probabilities from leaf counts, predictions, scores and
self-training state, including cloning and refitting with different classes.
The pipelines accept explicit Float32 `sample_weight` arrays. The generic
adapter widens them to the tree scorer's Float64 type and preserves the logical
order of strided views. The weighted oracle calls sklearn's fitted tree scorer
directly because passing weights through sklearn self-training requires metadata
routing.
Finite log probabilities allow 1e-12 absolute error for logarithm rounding.
Log probabilities for zero counts match exactly as negative infinity.

`python families/semi_supervised/tools/parity.py --unscored-classifier`
checks direct and nested self-training pipelines with a base exposing fit,
prediction and probabilities. It compares ordered classes, predictions and
iteration state against pinned sklearn and checks refits in the direct case.
The nested case also checks that the inner model returns an owned copy of its
classes. Probabilities agree within 2e-9 absolute, allowing for rounding in the
scaler and the graph affinity calculation.
Two nested cases disable probability inference and check log-probability
availability and values across fitting and cloning. One base lacks a
`predict` method. Both cases allow 2e-9 absolute error for rounding in graph
probabilities and their logarithms.
The probability-only cases check direct and nested fits, including a Float32
reader returning a strided matrix. The outer adapter uses the inner wrapper
directly and follows its conditional availability, including when a
zero-iteration fit succeeds with probabilities disabled. The cases compare
classes, pseudo-labels, and iteration state exactly. The Float32 case allows
1e-7 absolute error for graph affinity and probability rounding and checks
cloned fits with different class labels.
This command also checks that a Float64 scorer receives strided Float32
weights in row order through both direct scoring and a metadata alias.

`python families/semi_supervised/tools/parity.py --integral-labels` checks
multiclass logistic self-training pipelines with Int, Int32, Int64, and UInt64
labels against pinned sklearn. It checks signed `-1` as a class and
adjacent UInt64 classes above the range where Float64 represents every
integer. An explicit UInt64 class reader also exercises labels near
Int64's maximum, the upper bound accepted by logistic regression.
The oracle uses order-preserving integer codes with its reserved
`-1` sentinel. Predictions, class order, scores, and fitted self-training
state match exactly after decoding. Probabilities use the existing Float64
logistic tolerance of 2e-5 absolute for solver rounding and stopping.

Callable SVC fixtures compare a typed affine kernel with the equivalent
scikit-learn callable for binary and multiclass targets with both feature dtypes.
They check class order, predictions, pseudo-labels, termination, refits,
provider cloning, and weighted scores. Probabilities, log probabilities,
and decision values use the direct SVC bound of 3e-5 absolute to allow
for rounding in the Gram matrix, LIBSVM arithmetic, and probability fitting.
Tagged Float32 and Float64 SVC pipeline fixtures cover both kernel forms
and check fitted classes, predictions, pseudo-labels, iteration counts,
termination, and scoring. The sklearn comparison shifts the real class
labels together because its unlabeled sentinel reserves `-1`. Probabilities
use the same 3e-5 absolute bound.

Run `python families/semi_supervised/tools/parity.py --named-inputs` from the
Moxie root environment to include the pandas-backed named estimator fixtures
for both feature dtypes.
The graph score-routing fixtures compare exact scores for both dtypes. The
alias case calls sklearn's metadata router and terminal scorer directly because
the pinned `Pipeline.score` inserts `sample_weight=None` before routing.
Self-training score fixtures compare exact weighted and unweighted scores with
pinned sklearn for string-label GaussianNB in both dtypes and integer-label
LDA in Float64. They cover aliased routing, strided weight vectors, cloning,
refitting and named inputs.

Oracle checks use absolute tolerances of 2e-9 for Float64 graph/GaussianNB
probabilities, 3e-5 for Float32 graphs, and 5e-5 for Float32 GaussianNB. Float32
intermediate rounding and different matrix reduction orders explain these bounds
on the checked datasets; they are not universal error guarantees. Labels match
exactly away from probability ties. Near-tie label checks permit a maximizer
within 1e-14 for Float64 or 3e-7 for Float32. For example, a sklearn distribution
of `[0.5, 0.5000000000000001]` can be exactly tied in native arithmetic. Native
argmax chooses the first class on an exact tie. Iteration counts are checked
exactly on the oracle fixtures. The k-best boundary fixture checks the shared
selection count and confidence cutoff against scikit-learn and asserts native
row membership and pseudo-labels using input order for the tied candidates.

The binary and multiclass logistic regression compositions use absolute
tolerances of 2e-5 for probabilities and 1e-4 for log probabilities and decision
values with Float64 features. The corresponding Float32 bounds are 9e-4 and
3e-3, as in the logistic regression owner's Float32 oracle. These bounds
account for optimizer and rounding differences between native L-BFGS and the
pinned sklearn reference.

The linear discriminant analysis compositions use integer labels on Iris and
string labels on a binary fixture. Both match pinned scikit-learn's class order,
predictions, self-training iterations, pseudo-labels, and score. Float64
probabilities agree to 1e-10 absolute, allowing for differences between native
and LAPACK factorizations.

The BernoulliNB composition checks Float64 probabilities and log probabilities
within 2e-9 absolute to allow for differences in log normalization and
reduction order. Learned labels, iterations, predictions, and score match
the pinned oracle on the fixture.

The scaled GaussianNB pipelines check string class order, pseudo-labels,
iteration counts, termination, predictions, and score against the pinned oracle
for both feature dtypes. Probabilities use the GaussianNB tolerances above.
The fixtures also check class-list ownership, cloning, and named-table refits.
The scaled graph pipelines run the same checks with Float64
`LabelPropagation` and Float32 `LabelSpreading`, using the graph probability
tolerances above. They also verify that the pipeline rejects a class lookup
before fit.
Nested self-training pipelines check the same class ordering, outer iteration
state, predictions, score, and probabilities against scikit-learn with integer
and string targets. They also check that pipeline classes are owned and that
cloning permits an independent refit.

The calibrated SVC composition checks probabilities to an absolute tolerance
of 3e-5 for the binary and multiclass Float64 fixtures, allowing for
differences in LIBSVM kernel arithmetic and sigmoid optimization. Class order,
predictions, score, pseudo-label iterations, and termination match exactly on
these fixtures. The oracle executes pinned self-training and calibration
sources and requires the installed SVC wrapper and packaged LIBSVM sources to
match the same revision byte for byte.

The multiclass calibrated GaussianNB pipeline uses target arrays. The
calibrated SVC pipeline uses target lists. Both check Float32 and Float64
labels with Float64 features.
Class order, predictions, pseudo-labels, iteration counts, termination, and
scores match exactly, including explicit and aliased scoring with strided
weights. The fixtures use order-preserving label codes for the reference's
`-1` sentinel. Probabilities agree within 3e-5 absolute, allowing for differences
in sigmoid optimization and, for SVC, LIBSVM kernel arithmetic.

Direct SVC composition uses that same oracle. Binary and multiclass fixtures
with Float32 and Float64 features check probabilities, log probabilities, and
decision values within 3e-5 absolute, allowing for differences in LIBSVM
kernel arithmetic and probability fitting. They check classes, predictions,
score, pseudo-labels, iteration counts, and termination exactly.
The direct and calibrated SVC fixtures also compare exact weighted scores
using strided vectors and aliased metadata, verify clone request preservation,
and check that matrix-shaped weights raise.

Run `python families/semi_supervised/tools/parity.py --svc-probability-availability`
to check probability and log-probability availability against scikit-learn's
conditional pipeline methods. The cases cover built-in and callable
SVC kernels and the generic classifier adapter, including configuration
replacement, cloning, and refitting. Fitted probabilities and log probabilities
use the same 3e-5 absolute SVC tolerance.

Run `python families/semi_supervised/tools/parity.py --unscored-classifier`
to check fit-dependent availability with an explicit probability reader.
The probability-only fixture checks cloning, refitting with the reader
disabled, and returning probabilities after fit when the reader is available.
The Float32 list fixture checks single-output probabilities and log
probabilities in a pipeline, including class order and clone/refit behavior.
The oracle allows 1e-7 absolute error for probabilities and 1e-5 for log
probabilities to account for Float32 response rounding and scaler arithmetic.
The cutoff fixtures compare exact selection on either side of a Float32
rounding boundary and at equality. They cover native matrices and lists,
explicit readers, nesting, and the dedicated GaussianNB and logistic adapters.
Probability matrices allow 5e-6 absolute error for Float32 arithmetic.
