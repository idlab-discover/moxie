# Calibration

The implementation follows `sklearn.calibration` at revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. Fitting, prediction and native
SVG rendering use pure Mojo. The optional Matplotlib renderer uses Python
interop. NumPy, SciPy and scikit-learn are validation dependencies.

## Using the estimator

```mojo
from moxie.calibration import CalibratedClassifierCV, adapt_classifier
from moxie.naive_bayes import GaussianNB

# X and y are NuMojo arrays.
var model = CalibratedClassifierCV(
    adapt_classifier(GaussianNB()), method="sigmoid", cv=5
)
model.fit(X, y)
var probabilities = model.predict_proba(X_test)
var labels = model.predict(X_test)
```

`X` has shape `(n_samples, n_features)`; `y` and optional weights have shape
`(n_samples,)`. The concrete `fit`, `predict_proba`, `predict` and `score`
methods accept Float32 and Float64 NuMojo feature matrices. Each Float32 call
materializes one Float64 feature matrix before invoking the estimator or its
adapters. Contiguous inputs use NuMojo's `astype`, and strided inputs use
coordinate indexing to preserve their logical order. The associated `Input`
type used by generic estimators and displays is Float64. Targets, weights,
learned classes, predicted labels and probabilities also use Float64 arrays.
The estimator's `fit` accepts strided target and direct weight vectors.
It copies strided views into contiguous arrays in logical sample order.
`score` also accepts strided target views.
Inputs must be finite and nonempty. Class labels are integer-valued numbers
with magnitude at most `2**53 - 1`. Weights must be nonnegative with positive
finite sum. Learned arrays do not alias input arrays.

`classes_` is sorted. `predict_proba` returns `(n_samples, n_classes)` with
columns in that order. `predict` breaks ties in favor of the first class.
`get_classes()` returns an independent Float64 snapshot in probability-column
order and raises before fit. Generic callers can use `NumericClassifierClasses`,
including when a numeric calibrator is the final step of a Pipeline.
`score` computes weighted accuracy. Normal fitting replaces learned state;
a failed fit preserves the previous successful fit. `clone` clones the base
estimator configuration and returns an unfitted calibrator. A frozen base
estimator's clone retains its own fitted state.

Call `moxie.base.get_tags(model)` on any of the Float64-array,
numeric-label, or string-label calibrators. The [native tag record](../interfaces.md#estimator-tags)
reports two-dimensional feature input, disables the one-dimensional feature
flag, and leaves `_skip_test` false. These fields are available before and
after fit, independent of the base classifier and calibration method.
scikit-learn's sparse and Array API support flags are outside the native record.

Pass a numeric `moxie.compose.ColumnTable` to the same four methods to use
feature names. For example, `model.fit(ColumnTable(X, ["mass", "height"]), y)`
records those names in order as `feature_names_in_`.
The table uses unique string names. Appended numeric columns are gathered in
schema order and cast to the table's storage dtype before any Float32 widening.
Categorical and text columns require preprocessing. The ordinary weight
argument and the typed metadata overload both accept tables.
`CalibratedNumericClassifierCV` and `CalibratedStringClassifierCV` also
accept named tables for these four methods with their native label types.
Call `feature_names_in_()` on those wrappers to get an owned optional
snapshot of the fitted names. Their existing archive schemas preserve the names.
The [named-table oracle](../../tests/calibration/check_typed_tables.py) checks
the names, class order, predictions, and weighted accuracy against scikit-learn.
Its probability tolerance of `5e-6 * (1 + abs(expected))` allows for sigmoid
optimizer and probability rounding.

Calibration records the names from its own fit input, including for frozen
bases. It passes numeric matrices to base adapters. sklearn takes the names
from the first fitted base estimator. At inference a named table must match the
learned names and their order, and a bare matrix is accepted positionally
without a feature-name warning. `feature_names_in_` is `None` before fit,
after cloning, or after a successful bare-matrix fit. A failed fit preserves
the preceding names.

Constructor parameters are `estimator`, `method="sigmoid"`, `cv=None`,
`n_jobs=None`, and `ensemble="auto"`. Omitting `estimator` or passing
`estimator=None` constructs native `LinearSVC(random_state=0)` through the
built-in adapter. The typed `estimator` field and parameter record expose the
unfitted adapter immediately. Its fitted copies are in `calibrated_classifiers_`.
Pass `adapt_classifier(LinearSVC(...))` to customize the base classifier.
`cv=None` means five stratified folds. Explicit integers of at least two require each
class to have at least `cv` samples, as in sklearn. With `cv=None`, smaller
minority classes are allowed when the largest class has at least five samples.
The reference warns for that case; the native implementation emits no warning.
Pass a native `moxie.model_selection.KFold` or `StratifiedKFold` directly as
`cv`. The model stores the splitter configuration and generates folds from the
current training data at each fit. As in sklearn, each class must have at least
`n_splits` samples, and `LeaveOneOut` raises at fit time. Shuffled splitters
require an integer `random_state` because calibration uses the splitters' native
seeded entry point. The same seed reproduces the folds on repeated fits.

For grouped calibration use `GroupKFold` or `StratifiedGroupKFold` as
`cv` and supply one group per row to each fit.

```mojo
from moxie.model_selection import GroupKFold, SplitLabels

var model = CalibratedClassifierCV(adapt_classifier(GaussianNB()), cv=GroupKFold(3))
_ = model.fit(X, y, groups=SplitLabels(group_ids))
```

`SplitLabels` accepts rank-one Int64, Float32 or Float64 arrays or string
labels. The Float64, native numeric and string calibration wrappers accept the
same keyword for dense arrays and named tables. Combine it with
`sample_weight=`, `metadata=` or `fit_params=` using the corresponding
fit overload. Groups go to the splitter while per-sample weights continue to
follow their own routes. Grouped CV requires groups, and other CV settings
reject this keyword when it carries a value. Both ensemble and pooled fits
use the grouped folds. For pooled parity, the pinned sklearn reference needs
precomputed folds because its pooled fit forwards only estimator fit metadata
to `cross_val_predict`.

When a calibrator is the final step of a supervised Pipeline, pass
`groups_metadata={"groups": SplitLabels(group_ids)}` to `pipeline.fit(X, y, ...)`.
This typed dictionary carries groups through nested final pipelines as well.
The calibrator requests the standard key when its current splitter is grouped.
Pipeline rejects unused keys before fitting its steps. To request fit weights
in the same call, pass both typed dictionaries.

```mojo
_ = pipeline.fit(X, y,
    groups_metadata={"groups": SplitLabels(group_ids)},
    metadata={"scaler_weight": scaler_weights, "calibration_weight": calibration_weights},
)
```

Here the scaler requests `scaler_weight` and the calibrator requests
`calibration_weight` through `set_fit_request`. The base estimator may also
request its own weight key. A shared key can supply the same weights to
several consumers. The combined overload also traverses nested Pipeline
prefixes. A grouped TargetEncoder inside a prefix uses the routed group IDs
for out-of-fold training encodings. A scaler downstream can use its requested
weights on those encodings before the calibrator uses the groups for its own
folds.

`cv` also accepts `List[CalibrationSplit]`, where each split owns `train` and
`test` index lists. Use this representation for externally generated folds.
Index order and repeated training indices are preserved. Negative and
out-of-range indices, empty folds and empty split lists raise errors.
With `ensemble=False`, test indices must include every sample exactly once.
With `ensemble=True`, repeated holdouts and incomplete test coverage are allowed. `ensemble="auto"` means true except
for a frozen adapter. True fits one classifier/calibrator pair per fold and
averages probabilities. False fits one calibrator on out-of-fold responses
and refits the base classifier on all samples.

`n_jobs=None` or `1` fits folds serially. Positive values request that many
native CPU workers, capped by the number of folds. Negative values count back
from the logical CPU count. `-1` uses all logical CPUs up to that cap, and
`0` raises. Workers use MAX threads in the same process.
Custom adapters must support concurrent cloning and independent fits
when using multiple workers. Ensemble averaging, pooled response assembly
and the final pooled refit stay serial. Fitted pairs and errors are consumed
in split order.

`calibrated_classifiers_` stores fitted pairs. The pairs expose their estimator,
classes, method and native sigmoid/isotonic/temperature models. Sigmoid models
have `a_` and `b_`; temperature models have `beta_`. These private model types
are implementation details, not additional public sklearn estimators.

## Classifier adapter

Pass `adapt_classifier(estimator)` to `CalibratedClassifierCV`. The adapter
accepts dense classifiers that implement `ClassifierClasses` with numeric
NuMojo array targets, Float32 or Float64 array features, and decision scores
or probabilities in either floating dtype. The target array type determines
the component label dtype.
For example, pass `adapt_classifier(RidgeClassifier())` to calibrate
decision scores or `adapt_classifier(GaussianProcessClassifier())` to
calibrate probabilities. `MLPClassifier` also supplies probabilities for
single-label classification. Pass `adapt_classifier(FrozenEstimator(fitted_mlp))`
to calibrate a previously fitted MLP on separate data. Fitted classes come
from `get_classes()` in response-column order. These adapters use the
Float64 integral-label interface described below.
Use `make_numeric_calibrator(mlp, cv=3)` with an ordinary or frozen
single-label MLP to preserve its native targets and predictions. This includes
Boolean labels and adjacent Int64 labels above `2**53`.
Moxie widens Float32 MLP responses before fitting the sigmoid calibrator.
Scikit-learn evaluates the sigmoid objective in the response dtype. The
[MLP comparison](../../tests/calibration/check_numeric_classifier_adapter.py)
allows an absolute probability difference of `2e-4` for this precision difference.

The adapter also supports all five Naive Bayes classifiers, the default
type specialization of `SVC`, and dense `NuSVC` and `LinearSVC` with
`Float64`, `Float32`, `Int`, `Int32`, `Int64`, or `Scalar[DType.bool]`
labels. For `LinearDiscriminantAnalysis` and
`QuadraticDiscriminantAnalysis`, use Float32 or Float64 features with the
default `Int` label type and covariance type. The adapter widens Float32
decision scores for calibration.
Adapters with `predict_proba` also support direct use with
`CalibrationDisplay.from_estimator` after fitting. The adapter prefers
`decision_function` for calibration and uses `predict_proba` for displays.
With Naive Bayes it uses probabilities for both and accepts Float32 or Float64
features with the default integer label domain or a Boolean, signed or unsigned
integer, Float32, or Float64 `NumericDomain`. The adapter converts Float64 calibration targets to the
classifier's native numeric list or array and returns fitted classes in column
order. Integral labels must be between −(2⁵³ − 1) and 2⁵³ − 1 and exactly
representable in the component's target type. For example,
`adapt_classifier(LinearSVC[Float32]())` rejects 16777217
because Float32 rounds it to 16777216. For a Boolean base the Float64 adapter
accepts and returns the class codes 0 and 1. The adapter forwards explicit
weights to all five Naive Bayes classifiers, LogisticRegression, LinearSVC,
SVC and NuSVC. LDA and QDA require unweighted classifier fits. SVC and NuSVC
calibration expect feature input with a built-in kernel. For multiclass
calibration, both require the default one-vs-rest decision scores
(`decision_function_shape="ovr"`). This check
also applies through nested and frozen pipelines. Scikit-learn accepts the
three-class one-vs-one case, where three pairwise columns coincide with the
expected number of class columns. Moxie raises before calibrating those scores.
Binary SVC and NuSVC accept either decision shape because both yield one score
per sample. Use `make_numeric_calibrator` with `SVC[UInt64]`, `NuSVC[UInt64]`,
or `LinearSVC[UInt64]` and pass `List[UInt64]` to the resulting calibrator's
`fit` and `score` methods. Class metadata and predictions keep the UInt64
labels, including values above the Int64 range. The Float64 adapter retains
its integral label range of `[-(2**53 - 1), 2**53 - 1]`.

Use `make_numeric_calibrator(FrozenEstimator(fitted_nu_svc), cv=3)` to
preserve the base classifier's supported native label list. The
[NuSVC comparison](../../tests/calibration/check_nu_svc_adapter.py) checks
multiclass calibration and frozen binary calibration with adjacent Int64 labels
above `2**53`. It uses an absolute probability tolerance of `5e-6` for
differences in the SVM solver and sigmoid optimizer.

For `LogisticRegression[dtype, label_dtype]`, use Float32 or Float64 features
and signed or unsigned 8-, 16-, 32-, or 64-bit integer, Float32, or Float64
labels. `adapt_classifier` accepts both ordinary and fitted frozen bases.
The Float64 calibrator converts features and direct fit weights to the base
dtype for training and reads the fitted class order through `get_classes()`.
Float32 decision scores are widened for calibration. The calibrator's public
targets and predictions remain Float64 and must meet the exact integral label
bounds above. Use `make_numeric_calibrator` to retain the native label dtype.
The [typed logistic comparison](../../tests/calibration/check_logistic_adapter.py)
checks weighted pooled calibration and frozen multiclass calibration. The
absolute probability tolerance is `5e-6` against the Float64 reference.
The Float32 reference uses a `2e-4` tolerance because its working precision can
change the fit. Moxie uses Float64 working values for the logistic solver and
for calibration, and rounds the base classifier's responses to its own dtype.

For a Float64 pipeline ending in `SVC[]`, pass the entire pipeline to
`adapt_classifier`. Each calibration fold fits its own preprocessing and
SVC. The adapter reads class order from that fold's fitted SVC and uses
decision scores, so the SVC can keep its default probability setting.
For multiclass calibration, use the default one-vs-rest decision shape.
Direct fit weights reach the pipeline's final SVC.

```mojo
from moxie.calibration import CalibratedClassifierCV, adapt_classifier
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.svm import SVC

var calibrated = CalibratedClassifierCV(
    adapt_classifier(make_pipeline(StandardScaler(), SVC())), cv=3,
)
```

The [Pipeline parity test](../../tests/pipeline/calibrated_pipeline_parity.py)
compares held-out probabilities, predictions and class order after refitting
with pinned scikit-learn for both ensemble and pooled sigmoid calibration.
The probability tolerance allows rounding in scaling, SVC and sigmoid fitting.

For a pipeline ending in `SVC[Int64]`, `make_numeric_calibrator` keeps
`List[Int64]` classes and predictions, including adjacent labels above
`2**53`. Pass `FrozenEstimator(fitted_pipeline)` to calibrate a previously
fitted pipeline on separate data while retaining its preprocessing and SVC
state. The same parity test checks exact class order, predictions and accuracy,
with a `2e-7` absolute tolerance for multiclass probabilities after SVC
scoring, sigmoid fitting and row normalization.

Pass a dense numeric-label Pipeline ending in Naive Bayes to the same adapter.
For example, `CalibratedClassifierCV(adapt_classifier(make_pipeline(StandardScaler(),
GaussianNB())), cv=3)` learns a fresh scaler and classifier in each fold.
The adapter reads the fitted Pipeline's ordered classes and calibrates its
probabilities. Pipeline features and responses can use Float32 or Float64.
The adapter uses the numeric List or NDArray class storage exposed by
`ClassifierClasses` and applies the integral label range above.
Direct `sample_weight` weights calibration and reaches the final classifier
through the Pipeline's weighted fit. Its prefix fits without weights.

For independent weights, configure the Pipeline steps before adapting it and
pass metadata to the calibrator.

```mojo
var scaler = StandardScaler()
_ = scaler.set_fit_request(sample_weight="scaling")
var classifier = GaussianNB()
_ = classifier.set_fit_request(sample_weight="training")
var model = CalibratedClassifierCV(
    adapt_classifier(make_pipeline(scaler^, classifier^)), cv=3,
)
_ = model.fit(X, y, metadata={
    "sample_weight": calibration_weights.copy(),
    "scaling": scaling_weights.copy(),
    "training": training_weights.copy(),
})
```

The dictionary holds Float64 NDArrays. Calibration slices each requested
vector to the fold's training rows before converting it to the Pipeline's
metadata type. The calibrators receive the corresponding held-out rows of
`sample_weight`. With `ensemble=False`, the final Pipeline refit receives
the full requested vectors. Steps that request the same key share its vector.

The [Naive Bayes Pipeline parity check](../../tests/naive_bayes/calibration/calibrated_nb_pipeline_parity.py)
compares direct weights, separate aliases in Float64 ensemble folds, and a
shared weight in Float32 pooled calibration. It also covers pooled isotonic
calibration with Float32 scaling and MultinomialNB. It checks classes and
predictions exactly and allows absolute probability differences of `1e-7`
and `2e-6` for solver and scaling rounding.

`ClassifierCalibrationAdapter(estimator, read_classes, name)` also supports
custom classifiers with these input and target types and compatible response
traits. Supply a thin Mojo function that returns the fitted class labels as
a Float64 vector. `estimator()` borrows the fitted classifier for inspection.
Copies share a read-only snapshot, and fitting replaces the snapshot on
success. Updating adapter parameters preserves fitted state when the base
classifier supports fitted copying. Ordinary clones are unfitted.
Pass a `FrozenEstimator` handle directly to `adapt_classifier` for all five
fitted Naive Bayes classifiers with the feature and label types above,
`LinearDiscriminantAnalysis` and `QuadraticDiscriminantAnalysis` with the types
above, `LogisticRegression` with the feature and label types above,
`LinearSVC` with numeric labels, and `SVC[]`.
The generic frozen adapter also accepts classifiers implementing
`NumericClassifierClasses`, including a fitted pipeline whose final step
implements that trait. Integer-label LDA and QDA expose it with either
Float32 or Float64 features.

```mojo
var calibrated = CalibratedClassifierCV(adapt_classifier(frozen.copy()))
_ = calibrated.fit(X_calibration, y_calibration)
```

The generic overload supports fitted classifiers with Float32 or Float64
NDArray features and responses. It prefers decision scores when both
response traits are available. The adapter converts features to Float32
before requesting responses from a Float32 classifier, then widens those
responses to Float64 for calibration. Calibration targets, sample weights and calibrated
probabilities remain Float64. Widened Float32 probability rows use an
absolute sum tolerance of `1.001e-5` to account for rounding in the classifier.
Use `adapt_classifier(GaussianNB[dtype=DType.float32]())` to fit and calibrate
Float32 GaussianNB in cross-validation with the default integer label domain.
The same `dtype` parameter works for MultinomialNB, ComplementNB, BernoulliNB
and CategoricalNB. The adapter converts each training matrix to Float32 before
fitting. The discrete classifiers accumulate counts and return base
probabilities in Float64.
The adapter reads class labels in the order
returned by `get_classes()`. Class storage can be a supported numeric list or a
one-dimensional Int64, Float32 or Float64 NDArray. Labels must be integral
and have magnitude at most `2**53 - 1`. A classifier without the class metadata
trait can supply a reader to `ClassifierCalibrationAdapter`.

Copying the frozen handle shares the fitted estimator. Cloning the adapter
preserves that handle. Fitting keeps the base estimator frozen, and
`ensemble="auto"` fits one pooled calibrator.
Explicit sample weights affect only the calibration fit for a frozen model.

Use the typed constructor for classifiers that expose ordered classes through
`ClassifierClasses` and use `StringTarget` or `List[String]` labels. Pass the
base classifier directly. Examples include `GaussianNB[StringDomain]()`,
`LinearDiscriminantAnalysis[L=String]()` and `LinearSVC[String]()`.

```mojo
from moxie.calibration import CalibratedStringClassifierCV
from moxie.naive_bayes import GaussianNB, StringDomain

var calibrated = CalibratedStringClassifierCV(
    GaussianNB[StringDomain](), method="sigmoid", cv=2,
)
_ = calibrated.fit(X, string_labels)
var predictions = calibrated.predict(X)
```

Use vector or single-column `StringTarget` values at the calibration boundary,
including when the base classifier takes a list. Wrap a list with
`StringTarget(labels)`.
`classes_`, `get_classes()`, and `predict(X)` return `StringTarget` values
with the original strings. Probability columns follow sorted class order.
The classifier fits on the original labels in its own target type and
receives Float32 or Float64 features according to its input type. Explicit
Float64 sample weights work for accuracy scoring and for fitting with a
weighted or frozen base. Pass a fitted `FrozenEstimator` directly to the
constructor to calibrate on separate data. For multiclass `SVC[String]`,
use the default one-vs-rest decision scores and a built-in feature kernel.

The [string-list oracle](../../tests/calibration/check_string_list_labels.py)
checks classes, predictions, accuracy and probabilities for LDA, frozen
Float32 QDA, weighted LinearSVC and SVC against the pinned reference.

Use `CalibratedNumericClassifierCV` for classifiers whose targets and
`get_classes()` use rank-one Boolean, signed or unsigned 8-, 16-, 32-, and
64-bit integer, Float32, or Float64 arrays or native
`List[Int]`, `List[Int32]`, `List[Int64]`, `List[Scalar[DType.bool]]`,
`List[Float32]`, or `List[Float64]` values.
The constructor's `label_dtype` parameter defaults to Int64, which also
covers `List[Int]`. With `ClassifierClasses`, `make_numeric_calibrator`
can infer the label dtype from the supported numeric array target. It also
accepts classifiers that declare their label dtype through
`NumericClassifierClasses`. The factory accepts the same configuration
keywords as the constructor.

Direct `fit` and `score` accept target vectors or `(n_samples, 1)` target
arrays, including strided arrays, for both numeric calibrators. The Float64
entry point materializes an owned vector for column input before splitting.
String and numeric predictions and class arrays remain rank one. Native
calibration accepts columns with frozen estimators and for string temperature
scaling. The pinned scikit-learn comparisons use vectors for these cases.
Its pooled cross-validation path can misinterpret a target column and its
initial temperature encoding only recognizes string vectors. Mojo emits no
Python column-conversion warning. The model-selection adapters accept these
same target shapes, with rank-one out-of-fold predictions.

```mojo
from moxie.calibration import CalibratedNumericClassifierCV, make_numeric_calibrator
from moxie.naive_bayes import GaussianNB, NumericDomain
from moxie.svm import LinearSVC

var calibrated = make_numeric_calibrator(
    GaussianNB[NumericDomain[DType.float32]](), method="temperature", cv=3,
)
_ = calibrated.fit(X, float32_labels)

var list_calibrated = CalibratedNumericClassifierCV(LinearSVC[Int64](), cv=3)
_ = list_calibrated.fit(X, list_labels)  # list_labels is List[Int64]
```

`classes_`, `get_classes()` and `predict` preserve the label storage, dtype
and values, including Boolean arrays and adjacent Int64 or UInt64 classes above `2**53`.
Boolean probability columns follow `[False, True]` when both classes are present.
Floating labels must be finite, integer-valued classification targets in the
shared label engine's range. The folds fit their classifiers on the original labels.
Calibration works with consecutive class codes internally and returns
Float64 probabilities in sorted class order. Numeric lists are converted to a
same-dtype vector for class encoding. Each fold receives labels in the base
classifier's native container. The typed entry point accepts
Float32 and Float64 feature arrays, strided targets, explicit Float64 sample
weights, and fitted `FrozenEstimator` handles. With a frozen classifier,
the calibration data must cover the same classes as the fitted base.
Generic callers can use the `NumericClassifierClasses` trait. The pinned reference's
numeric temperature path requires consecutive IDs, so the temperature parity
cases encode the reference labels and compare its predictions in the original
domain. Sigmoid and isotonic pass the original labels to both implementations.

`CalibrationEstimator` extends the shared configuration/clone contract. It
requires `fit(X, y, sample_weight=None)`, `class_labels()`, `response(X)`, and
`uses_probabilities()`. Its `is_frozen()` defaults to false.

- `class_labels()` returns sorted numeric labels after fitting. A fold may expose
  a sorted subset of the global classes. Ensemble sigmoid/isotonic calibrators
  map these columns back to `classes_`; unobserved classes receive zero before
  normalization. Pooled out-of-fold probability responses insert zero columns
  for missing classes. Pooled decision responses use the reference's minimum
  finite score and reject incomplete folds with only one or two classes.
  Temperature ensemble folds still require all training classes.
- `response()` returns the preferred decision response when available,
  otherwise probabilities. Binary decisions have shape `(n_samples, 1)`.
  Multiclass decisions and probability responses have one column per class.
- Probability responses must be in `[0, 1]` and row sums must be within
  `probability_sum_tolerance()` of one. The default is `1e-8`. The wrapper
  selects the positive-class column for binary sigmoid and isotonic fitting.
- Adapters without weighted fitting must reject nonempty weights explicitly.
  The wrapper passes None when the caller did not provide weights.
- A frozen adapter must preserve fitted state in its clone and make fit a
  no-op. Training and calibration datasets should be disjoint, as with sklearn.

See [Centroid](../../examples/calibration_support/calibration_centroid.mojo) for a complete native adapter that
learns weighted class centroids. It is an example classifier, not the default
classifier or a substitute for another family's estimator.

For generic code adapting a `FrozenEstimator[LinearSVC[Label]]`, call
`adapt_classifier[Label](frozen^)` to select the LinearSVC overload explicitly.
Calls with a concrete supported label type can infer the overload.

`get_params(deep=True)` returns `CalibratedClassifierParams[E]`, including the
base estimator. Its nested typed parameters remain accessible through
`params.estimator.get_params()`. No flattened `estimator__name` mapping is
provided. Change the record and call `set_params(params)`; refit to use the new
configuration. The keyword overload `set_params(estimator=..., method=...,
cv=..., n_jobs=..., ensemble=...)` updates only the named parameters; resetting
`n_jobs` to None requires the full record. Wrap a splitter as
`CalibrationCV(splitter)` when using the optional `cv` keyword in `set_params`.
`fit` and `set_params` return a mutable borrow of the calibrator, following
Moxie's fluent estimator contract. The family adapter's optional-weight `fit`
method remains a no-result operation.

## Fitting methods

Sigmoid uses Platt's smoothed targets and weighted logistic loss, including
score rescaling at absolute values of 30 or greater. A two-parameter Newton
method with backtracking solves this convex objective. Optimization failures
raise an error. This differs from sklearn's L-BFGS optimizer, so coefficients
need not match bit for bit.

Isotonic uses weighted pool-adjacent-violators fitting after sorting and merging
duplicate scores. Predictions use linear interpolation and clip outside the
training range. Scores separated by less than `1e-15` merge, matching the
reference's Float64 resolution rule. Calibration converts its Float64 arrays to Lists and delegates to Moxie's
`IsotonicRegression[DType.float64](out_of_bounds="clip")`. That owner removes
redundant knots without changing the interpolated function. Calibration retains
its stricter rejection of negative weights and nonfinite weighted results.
The sigmoid and temperature optimizers remain unchanged.

Temperature fits the inverse temperature over log-beta in `[-10, 10]` using
bounded golden-section minimization of weighted multinomial log loss.
Binary decisions become `(-score, score)`. Inputs that look like probabilities
become `log(p + 1e-12)`, following the reference. Stable softmax produces the
probabilities. The optimizer differs from SciPy's bounded Brent search.

Sigmoid and temperature calibration use Numax's Float64 scalar `exp` and
`log`. The sigmoid objective uses `std.math.log1p` to preserve small loss
terms. Numax's array `log1p` calls the same stdlib primitive and would
materialize an array for this scalar operation.

The pinned sklearn temperature wrapper does not encode nonconsecutive numeric
labels before its multinomial loss. This implementation always encodes labels
as consecutive class indices and maps predictions back through `classes_`.
Temperature wrapper parity therefore uses explicitly encoded reference labels
and maps the reference predictions back. This is a deliberate correction of
that reference defect, covered by the nonconsecutive-label cases.

Multiclass sigmoid/isotonic fits one calibrator per class, then normalizes.
If all return zero, the output is uniform. Binary outputs use the positive
probability and its complement. As in the reference, each fold's
probabilities in `(1, 1 + 1e-5]` are set to exactly one before averaging.

## Calibration curves

`calibration_curve(y_true, y_prob, pos_label=None, n_bins=5, strategy="uniform")`
returns a tuple `(prob_true, prob_pred)` of one-dimensional Float64 arrays.
Only occupied bins are returned. Interior boundaries belong to the lower bin.
Uniform edges are `j * (1 / n_bins)` with an exact final edge, as computed by
`numpy.linspace`, so probabilities one ulp around an edge fall in the same bin
as in the reference. Quantile edges reproduce `numpy.percentile`'s linear
method, including its `q * 100 / 100` rounding and its interpolation from the
upper neighbour when the fractional position is at least one half. `n_bins`
accepts a positive integer or `"cube_root"`, which evaluates
`ceil(n_samples ** (1 / 3))` using the reference's Float64 power expression.
Numeric labels outside the usual `{0, 1}` or `{-1, 1}` sets require
`pos_label`. Float32 and Float64 arrays accept shape `(n,)` or `(n, 1)`.
Noncontiguous inputs are materialized in logical order, and Float32 inputs
are widened before binning. Output statistics remain Float64, matching the
reference's weighted bin counts. String labels use `List[String]` and require
an explicit string `pos_label`. Native display factories use Float64 arrays.

## Calibration displays

`CalibrationDisplay(prob_true, prob_pred, y_prob, estimator_name=None,
pos_label=None)` owns independent copies of its input arrays. `line_`, `ax_`
and `figure_` are optional native records, initially unset. `plot()` populates
them. `from_predictions(...)` computes the curve, retains `y_prob`, validates
binary labels and plots. `from_estimator(...)` selects the requested class's
probability column, defaulting to the second class, then follows the same path.
Names, axis labels and the default square markers follow the reference.

`CalibrationDisplayEstimator` supplies `class_labels()`,
`calibration_probabilities(X)` and `display_name()`. This explicit adapter
replaces Python's reflection on class names and `predict_proba` availability.
`CalibratedClassifierCV` and the example centroid classifier implement it.
The probability accessor is separate from the base classifier's preferred
calibration response, which may be a decision score.

```mojo
from moxie.calibration import CalibrationDisplay, CalibrationAxes

var axes = CalibrationAxes()
var display = CalibrationDisplay.from_estimator(model, X_test, y_test, ax=axes)
display.figure_.value().savefig("builds/reliability.svg")
```

Pass the same mutable `CalibrationAxes` to multiple `plot`, `from_predictions`
or `from_estimator` calls to overlay curves. The reference line appears only
once. Set `ref_line=False` to omit it on new axes. The supported style keywords
are `color`, `alpha`, `marker` (`"s"`, `"o"`, or empty), and `linestyle`
(`"-"`, `"--"`, `":"`, or empty). A `name` passed to plot changes its legend
entry without changing the constructor's `estimator_name`.

`CalibrationLine` stores line coordinates and style. `CalibrationAxes` stores
lines, labels and reference-line state. `CalibrationFigure.savefig` writes
SVG using Mojo only. Display attributes are owned snapshots of the axes at
the time of that plot; later changes to another display do not mutate an older
figure. This ownership model replaces Matplotlib's shared mutable artists.
`plot` requires finite, nonempty coordinate vectors, mutates in place and
returns nothing.

### Matplotlib rendering

With Matplotlib installed in the Python environment used by Mojo, pass an
existing native display to `plot_matplotlib`. It also accepts displays built
by `from_predictions` or `from_estimator`.

```mojo
from std.python import Python
from moxie.calibration_matplotlib import plot_matplotlib

var plot = plot_matplotlib(display, plot_kwargs=Python.dict(lw=2.5))
_ = plot_matplotlib(other_display, ax=plot.ax_, name="Second model")
_ = plot.figure_.savefig("reliability.png")
```

Pass arbitrary Matplotlib line properties as a Python dictionary in
`plot_kwargs`. Matplotlib resolves aliases such as `lw` and validates the
values. The result holds the live `line_`, `ax_` and `figure_` Python handles.
Omit `ax` to create a figure, or pass an Axes to overlay curves. The default
reference line appears once per axes. The native display retains its own
plot records.

## Fit metadata

`CalibratedClassifierCV` implements `WeightedSupervisedEstimator`. A Pipeline
ending in this calibrator accepts `fit(X, y, sample_weight=weights)` for the final
step. The reference Pipeline with metadata routing disabled uses
`calibratedclassifiercv__sample_weight` for that step. To send weights to
preprocessing as well, use [Pipeline fit metadata](#pipeline-fit-metadata).

Pass `metadata=Dict[String, NDArray[DType.float64]]` to `fit` to enable typed
sample-weight routing for that call. The overload is available on
`CalibratedClassifierCV`, `CalibratedNumericClassifierCV`, and
`CalibratedStringClassifierCV` for Float32 and Float64 feature arrays. The
`sample_weight` key weights the calibrator. The base classifier's fit request
controls whether the same vector, a named alias, or no weights reach its fit.
Each fold receives the corresponding rows of each vector, and a pooled
classifier's final refit receives its full vector.

```mojo
var base = GaussianNB()
_ = base.set_fit_request(sample_weight=String("training_weight"))
var model = CalibratedClassifierCV(adapt_classifier(base^), cv=3)
_ = model.fit(X, y, metadata={
    "sample_weight": calibration_weights.copy(),
    "training_weight": classifier_weights.copy(),
})
```

Configure the request on the classifier before adapting it. A request of
`True` forwards `sample_weight`, `False` declines it, and an unset request on
a weighted base raises if `sample_weight` is supplied. Frozen and unweighted
bases accept `sample_weight` for calibration only. Unrecognized keys raise.
Weighted bases without a request provider have an unset request.
The implicit `LinearSVC(random_state=0)` requests `sample_weight` by default.
An explicitly supplied LinearSVC keeps its own request.
`get_estimator_fit_request()` returns an owned snapshot of the base request
when available. Each native call enables routing by passing the typed dictionary.
Direct `fit(X, y, sample_weight=...)` retains its existing behavior.
For pooled fits Moxie resolves aliases once, before splitting. The pinned
scikit-learn path resolves them again in `cross_val_predict` and rejects the
already-resolved key. The pooled alias oracle disables that second routing
step to check the resulting classifier and calibration weights.

### Typed base fit arguments

Call `CalibratedClassifierCV.fit(X, y, fit_params=arguments)` to pass
estimator-specific arguments of different Mojo types in a record conforming to
`CalibrationFitParams`. The record's associated `Base` is the calibration
adapter type. The overload also works with `CalibratedStringClassifierCV` and
`CalibratedNumericClassifierCV`. Each accepts its usual target container and
Float32 or Float64 feature arrays or named tables. The native-label wrappers
pass dense Float64 class codes to the record's `fit` method. Calling
`estimator.fit(X, y, sample_weight)` on the supplied adapter decodes those
codes to the base classifier's original labels.

Implement `select_rows(train, sample_count)` to gather per-sample arguments
in the order of the training indices and preserve scalar settings. The record
decides which fields are sample-aligned. In scikit-learn, the length of each
array-like keyword argument determines whether it is sliced. Implement
`fit(estimator, X, y, sample_weight)` to apply the selected arguments to the
supplied base clone. With `ensemble=False`, the final refit receives the
original record and all the training rows. For `n_jobs > 1`, both methods
must support concurrent calls on independent folds, sharing only read-only
input state.

The optional `sample_weight` also weights the calibrator. The record receives
the corresponding training weights for each fold and the original logical
weights for the final pooled refit. Other fields apply to the base fit only.
Records are supplied per call. The [typed fit examples](../../tests/calibration/test_fit_params.mojo)
use a row-aligned list and a scalar with adapted LinearSVC and GaussianNB.
The [pinned sklearn comparison](../../tests/calibration/check_fit_params.py)
checks the returned classes, predictions and probabilities.

### Pipeline fit metadata

Use `set_fit_request(sample_weight=...)` on the calibrator to request
calibration weights from a parent Pipeline. Use the base classifier's own
request to configure training weights.

```mojo
var scaler = StandardScaler()
_ = scaler.set_fit_request(sample_weight=String("scale_weight"))
var base = GaussianNB[StringDomain]()
_ = base.set_fit_request(sample_weight=String("training_weight"))
var calibration = CalibratedStringClassifierCV(base^, cv=2)
_ = calibration.set_fit_request(sample_weight=String("calibration_weight"))
var pipeline = make_pipeline(scaler^, calibration^)
_ = pipeline.fit(X, y, metadata={
    "scale_weight": scale_weights.copy(),
    "training_weight": training_weights.copy(),
    "calibration_weight": calibration_weights.copy(),
})
```

Use `True` to request the standard key, `False` to decline it, or `None`
to reset the request to unset. Pipeline validates the keys before fitting
any step. The same key can supply several consumers. Each consumer reads
its own requested key, so an aliased calibration request and a base request
for the standard key can receive different vectors. The pinned sklearn
router reports a conflict when those inputs contain different vectors.
A calibrator that declines weights can still receive a base-only alias in
Moxie. The pinned reference inserts `sample_weight=None` into its inner
routing call and requires an unset calibration request for this case.
Direct calibrator calls use `sample_weight` for calibration, including the
direct typed dictionary shown above. `set_fit_request` controls parent calls.
For a Pipeline ending in the Float64-array `CalibratedClassifierCV`, read
the fitted class order from `pipeline.estimator.classes_`.

The [implicit LinearSVC parity check](../../tests/calibration/default_fit_parity.py)
takes the compiled `test_default_fit_routing.mojo` binary as its argument.
It checks Float32 pooled direct fit and Float64 ensemble Pipeline fit against
the pinned reference. Class order and predictions must agree exactly.
The absolute probability tolerance of `1e-7` allows solver and sigmoid rounding.

## Score metadata

Use `set_score_request(sample_weight=...)` when a parent such as
`Pipeline` routes scoring weights to calibration. Pass `True` for the
`sample_weight` key, an ASCII identifier for an alias, `False` to decline
weights, or `None` to restore the unset request. The default unset request
raises if a parent attempts to route `sample_weight`.
`CalibratedStringClassifierCV` and `CalibratedNumericClassifierCV` expose the
same score request. Their Naive Bayes archives preserve it before and after fit.

```mojo
var calibration = CalibratedClassifierCV(cv=3)
_ = calibration.set_score_request(sample_weight=String("evaluation_weight"))
var pipeline = make_pipeline(StandardScaler(), calibration^)
_ = pipeline.fit(X, y)
var accuracy = pipeline.score(X_test, y_test, metadata={
    "evaluation_weight": test_weights.copy(),
})
```

`get_metadata_routing().score` returns an owned snapshot of the wrapper's
score request. Its `fit` entry describes the calibrator's own fit request.
`CalibratedClassifierCV.get_estimator_fit_request()` exposes the base
classifier's independent fit request. Cloning retains both requests
and drops fitted calibration state. Direct `score(X, y, sample_weight=...)`
uses the supplied weights regardless of the request. Pipeline takes a typed
metadata dictionary per call. It raises if that dictionary contains a key
declined by all steps.
An alias can be passed on its own. The pinned scikit-learn `Pipeline.score`
also adds its default `sample_weight=None` to the routing call, so its
validator raises for an alias-only terminal request. The parity check
resolves the alias through the reference router and compares the resulting
weighted score using the standard key.

### Model-selection metadata

Use `CalibratedCVAdapter` with `CalibratedClassifierCV` and Float64 array
labels to route fit weights through `cross_val_predict`.

```mojo
from moxie.calibration import CalibratedCVAdapter
from moxie.model_selection import cross_val_predict

# Configure the base alias before constructing the calibrator.
_ = model.set_fit_request(sample_weight=True)
var adapter = CalibratedCVAdapter(model)
var labels = cross_val_predict[type_of(adapter)](
    model, X, y, adapter, metadata={
        "sample_weight": calibration_weights.copy(),
        "training_weight": classifier_weights.copy(),
    },
)
```

The example expects the base classifier to request `training_weight`.
The adapter validates the outer fit keys against both requests. It selects
training rows for each vector before handing them to the calibrator, which
then routes the weights within its own folds. With no outer `cv`, the adapter
uses five stratified folds. Supply a splitter or materialized splits to
override them. The prediction adapter returns Float64 labels in input row
order and supports `method="predict"`.

For string vectors or single-column targets, construct `CalibratedStringCVAdapter(model)`
from a `CalibratedStringClassifierCV`. Its predictions are a `StringTarget`
in input row order. Pass the fit weights as `metadata`, using the same keys
as for the Float64 adapter.

```mojo
from moxie.calibration import CalibratedStringCVAdapter

var string_adapter = CalibratedStringCVAdapter(string_model)
var string_labels = cross_val_predict[type_of(string_adapter)](
    string_model, X, string_y, string_adapter, metadata=fit_weights,
)
```

The string adapter uses five stratified folds by default. When supplying a
custom stratified splitter, pass `split_target=string_adapter.split_target(string_y)`
so the splitter receives rank-one class codes for either target shape.
The prediction call accepts only fit metadata keys. Callers with an already
resolved dictionary can pass it using `fit_metadata`.

Construct `CalibratedNumericCVAdapter(numeric_model)` from a
`CalibratedNumericClassifierCV` to use its native numeric targets with
the same `metadata` argument as the Float64 adapter. Each fold fits and
scores with the model's original target type. Out-of-fold predictions
are a rank-one `NDArray` with the calibrator's label dtype, including when
the model takes List targets. Int64 labels retain their full precision.
The adapter defaults to five stratified folds. When passing a splitter that
expects rank-one class codes, use `split_target=adapter.split_target(numeric_y)`.
Pass these codes for explicit splitters with Int64 column targets as well,
since model selection would otherwise pass the Int64 array directly to the
splitter. The Float64 adapter exposes the same method. All three adapters
accept a vector or a single-column target of shape `(n_samples, 1)` for
prediction, scoring, curves and search. The native numeric adapter also
accepts its estimator's List target type.

Default stratification and `split_target(y)` for native numeric calibration
use the same label domain as the calibrator's fit. The resulting Int64
codes preserve class identity for all supported label dtypes, including
adjacent UInt64 labels above the signed Int64 range.

For Float32 feature arrays, pass the array alongside the calibrator when
constructing the adapter, for example `CalibratedCVAdapter(model, X)`. The
second argument supplies the feature dtype. Model selection
gathers rows in the original feature dtype. Each fit, prediction, or score
widens its selected rows at the calibration boundary, as in a direct Float32
calibration call. Labels and weights keep their existing types. The
single-argument constructors select Float64 features.

For `cross_val_score` and `cross_validate`, all three adapters accept a
single typed `metadata` dictionary in place of scikit-learn's `params`. The
adapter resolves the calibrator's fit request, its base estimator's fit
requests and the calibrator's score request before running folds. The default scorer uses
weighted accuracy on the outer test rows. A key can supply multiple methods
when they explicitly request the same name. The explicit `fit_metadata` and
`score_metadata` arguments also work for `cross_val_score` and `cross_validate`.
The [model-selection check](../../tests/calibration/check_cv_routing.py)
compares outer predictions and scores against pinned scikit-learn.

For multiple accuracy measurements in one `cross_validate` call, pass a
typed scorer list and the corresponding metric names in order. Configure
each scorer with `set_score_request` to give it an independent weight alias
or decline weights with `False`. An unconfigured scorer uses the
calibrator's score request.

```mojo
from moxie.model_selection import cross_validate

comptime Adapter = type_of(adapter)
var weighted = adapter.default_scorer()
_ = weighted.set_score_request(sample_weight="scoring_weight")
var plain = adapter.default_scorer()
_ = plain.set_score_request(sample_weight=False)
var scorers: List[Adapter.Scorer] = [weighted^, plain^]
var result = cross_validate[Adapter](
    model, X, y, adapter, scorers, ["weighted", "plain"],
    metadata={
        "sample_weight": calibration_weights.copy(),
        "training_weight": classifier_weights.copy(),
        "scoring_weight": scoring_weights.copy(),
    },
    return_train_score=True,
)
```

Each fold fits one calibrator with its training-row weights. Each scorer
receives its requested weights for the rows it scores. Use `scoring=` with
one configured scorer in the single-scorer overload. The
[multimetric comparison](../../tests/calibration/check_cv_multimetric_routing.py)
checks both weighted and unweighted train and test accuracy against pinned
scikit-learn.

Use the same adapters with `GridSearchCV`, `RandomizedSearchCV`,
`validation_curve`, and `learning_curve`. Pass heterogeneous search and
validation-curve candidates as `CalibrationSearchValue`. Its alternatives are
`String` for `method`, `Bool` or `"auto"` for `ensemble`, and `Int` or
`None` for `cv` and `n_jobs`. The search keeps the configured base estimator;
supported candidates update only these top-level parameters. With the default
accuracy scorer, pass a `Dict[String, NDArray[DType.float64]]` as `metadata`
to search fit.

```mojo
from moxie.calibration import CalibrationSearchValue
from moxie.model_selection import GridSearchCV

var methods: List[CalibrationSearchValue] = [
    CalibrationSearchValue("sigmoid"), CalibrationSearchValue("isotonic"),
]
var search = GridSearchCV[type_of(adapter)](model, {"method": methods^}, adapter)
_ = search.fit(X, y, metadata=all_weights)
var weighted_score = search.score(
    X_test, y_test, metadata={"scoring_weight": test_scoring_weights.copy()},
)
```

Search selects fit weights on the outer training rows, scoring weights on
the scored rows, and uses the full fit vectors when refitting the best
estimator. Search fit also accepts a list of configured accuracy scorers
with independent request aliases. After refit, pass the evaluation weights
to `score(X_test, y_test, metadata=...)` using the selected scorer's request
key. For multimetric searches, `refit="metric_name"` selects the scorer.
The score dictionary accepts that scorer's alias, including when the same
alias was also used for fitting. Each weight must align with the evaluation
rows. Call `score(X_test, y_test)` for unweighted accuracy. The
[pinned comparison](../../tests/calibration/check_cv_multimetric_routing.py)
calls the selected scikit-learn scorer on the refitted classifier with the
resolved `sample_weight`. At the pinned revision, scikit-learn's multimetric
search `score` passes the alias through and raises an unexpected keyword
error. Moxie resolves the alias before scoring.

Both curve functions accept `metadata=all_weights` in place of scikit-learn's
`params`. The same dictionary supplies calibration, base-classifier and
scoring requests. Each training fit receives its selected fit weights.
Training and test scores each receive the corresponding scoring weights,
including when `learning_curve` selects a shorter or shuffled training subset.
Both curves support default folds, materialized folds and an explicit splitter.
Pass splitter labels and groups through `split_target=` and `groups=`.
For separately resolved metadata, pass `fit_metadata=` and `score_metadata=`
to the search or curve. The [scoped parity check](../../tests/calibration/check_cv_routing.py)
compares both curves with the pinned reference.

For `permutation_test_score`, pass the same `metadata=all_weights` dictionary
with the default accuracy scorer or an explicit `scoring=` scorer. The
calibration and classifier weights stay aligned to feature rows and are
selected on each training fold. Scoring weights stay aligned to the same
rows and are selected on each test fold. Each permutation shuffles only the
target. Default and native splitter folds are generated again for each
shuffled target, and materialized folds stay fixed. For a native splitter
that needs converted labels, pass a `split_target=` function so it receives
the current target. Pass `groups=SplitLabels(...)` separately to constrain
the shuffle and supply group codes to a native splitter. The
[permutation check](../../tests/calibration/check_permutation_routing.py)
compares the observed score, permutation scores and p-value with pinned
scikit-learn using default, materialized and native splitter folds.

### Grouped calibration inside outer cross-validation

Use `GroupedCalibratedCVAdapter` with `CalibratedClassifierCV` for Float64
labels. Use `GroupedCalibratedNumericCVAdapter` with
`CalibratedNumericClassifierCV` for native numeric lists, vectors, and
single-column targets, or `GroupedCalibratedStringCVAdapter` with
`CalibratedStringClassifierCV` for `StringTarget`. Each adapter accepts
Float32 or Float64 features. Pass the inner splitter's groups and
optional weight aliases in a typed `GroupedCalibrationMetadata` record
as `fit_metadata=` to `cross_validate`, `cross_val_score`, or
`cross_val_predict`. The adapter selects both groups and weights on each
outer training fold. Pass any outer splitter groups separately through its
`groups=` argument. The two splitters can use different group assignments.
For scoring, use a separate record containing the requested score weights.
Numeric out-of-fold predictions are rank-one arrays in the native label
dtype. String predictions are `StringTarget` values with one label per row.
For an explicit outer splitter that needs rank-one labels, pass
`split_target=adapter.split_target(y)` to encode native labels as split
indices. Use this argument for Int64 column targets with `GroupKFold`,
whose splitter interface accepts a rank-one array.

```mojo
var adapter = GroupedCalibratedCVAdapter(model, X)
var fit = GroupedCalibrationMetadata(
    groups=SplitLabels(inner_group_ids), weights=fit_weights.copy(),
)
var score = GroupedCalibrationMetadata(groups=None, weights=score_weights.copy())
var result = cross_validate[type_of(adapter)](
    model, X, y, adapter, cv=GroupKFold(3), groups=outer_group_ids.view(),
    fit_metadata=fit, score_metadata=score,
)
```

Here `model` is configured with a grouped inner splitter and its fit and
score weight requests. Both group vectors align with the original feature
rows. `SplitLabels` preserves equality and sorted group order, including for
Int64 IDs above the exact Float64 integer range. The
[nested CV comparison](../../tests/calibration/check_grouped_model_selection.py)
checks outer splits, held-out class predictions and probabilities, and
weighted accuracy against pinned scikit-learn. It covers Float64 labels,
Int64 labels above the exact Float64 integer range, UInt64 labels above the
signed Int64 range, and string labels. The integer cases also check the
default stratified splitter on single-column targets.
The string case uses Float32 features. The adapter widens these before
calibration, so the comparison checks the widened Float64 reference at
`1e-7` absolute and relative tolerance and also checks the Float32 reference
at `6e-5` absolute tolerance for its different response and sigmoid precision.

### Grouped calibration in search and curves

The same adapters work with `GridSearchCV`, `RandomizedSearchCV`,
`validation_curve`, and `learning_curve`. The searches accept the fit and
score records as positional arguments to `fit`. The curves use
`fit_metadata=` and `score_metadata=`. A learning curve selects the inner
groups and fit weights for each training prefix. Each prefix needs enough
distinct inner groups for the configured splitter. Search refits the winning
configuration with the full fit record.

```mojo
comptime Adapter = type_of(adapter)
var search = GridSearchCV[Adapter](
    model,
    {"method": [CalibrationSearchValue("sigmoid"), CalibrationSearchValue("isotonic")]},
    adapter,
)
_ = search.fit(
    X, y, fit, score, cv=GroupKFold(3), groups=outer_group_ids.copy(),
    split_target=adapter.split_target(y),
)
var weighted_accuracy = search.score(X, y, metadata=score)
```

Here `fit` and `score` are the same `GroupedCalibrationMetadata` records
used for outer CV. The candidate values change the calibration method and
preserve the grouped inner splitter. For probabilities after a search on
Float32 features, call `search.best_estimator_().predict_proba(X)`. This
uses the calibrator's Float32 overload. For string labels on Float32
features, call `search.best_estimator_().predict(X)` for the same reason.
The nested CV comparison also checks both search types, both curves, and the
full-data grid refit's probabilities against the Float64 oracle.

## Native model files

Choose the schema from `moxie.calibration_serialization` that matches the
calibrator's base estimator. Each schema accepts fitted and unfitted models.
Calibration state version 4 preserves an explicit fit request, an optional
score request, and optional fitted feature names. Earlier models load with
an unset fit request. With an unset fit request, the schemas write version 3
for an explicit score request, version 2 for fitted feature names alone,
and version 1 for the remaining models. Version 5 preserves grouped splitter
settings along with any fit request, score request and fitted names. Groups
are per-fit input and are supplied again if a loaded model is refit.

| Base estimator | Schema |
| --- | --- |
| Default LinearSVC or `adapt_classifier(LinearSVC(...))` | `CalibratedClassifierCVSchema` |
| `adapt_classifier(FrozenEstimator(LinearSVC(...)))` | `CalibratedFrozenLinearSVCClassifierCVSchema` |
| `adapt_classifier(SVC(...))` | `CalibratedSVCClassifierCVSchema` |
| `adapt_classifier(FrozenEstimator(SVC(...)))` | `CalibratedFrozenSVCClassifierCVSchema` |
| `adapt_classifier(GaussianNB(...))` | `CalibratedGaussianNBClassifierCVSchema` |
| `adapt_classifier(FrozenEstimator(GaussianNB(...)))` with Float64 features | `CalibratedFrozenGaussianNBClassifierCVSchema` |
| `adapt_classifier(FrozenEstimator(GaussianNB[dtype=DType.float32](...)))` | `CalibratedFrozenGaussianNBFloat32ClassifierCVSchema` |
| `adapt_classifier(MultinomialNB(...))` | `CalibratedMultinomialNBClassifierCVSchema` |
| `adapt_classifier(FrozenEstimator(MultinomialNB(...)))` | `CalibratedFrozenMultinomialNBClassifierCVSchema` |
| `adapt_classifier(ComplementNB(...))` | `CalibratedComplementNBClassifierCVSchema` |
| `adapt_classifier(FrozenEstimator(ComplementNB(...)))` | `CalibratedFrozenComplementNBClassifierCVSchema` |
| `adapt_classifier(BernoulliNB(...))` | `CalibratedBernoulliNBClassifierCVSchema` |
| `adapt_classifier(FrozenEstimator(BernoulliNB(...)))` | `CalibratedFrozenBernoulliNBClassifierCVSchema` |
| `adapt_classifier(CategoricalNB(...))` | `CalibratedCategoricalNBClassifierCVSchema` |
| `adapt_classifier(FrozenEstimator(CategoricalNB(...)))` | `CalibratedFrozenCategoricalNBClassifierCVSchema` |
| `adapt_classifier(LinearDiscriminantAnalysis(...))` | `CalibratedLDAClassifierCVSchema` |
| `adapt_classifier(QuadraticDiscriminantAnalysis(...))` | `CalibratedQDAClassifierCVSchema` |
| `adapt_classifier(FrozenEstimator(LinearDiscriminantAnalysis(...)))` | `CalibratedFrozenLDAClassifierCVSchema` |
| `adapt_classifier(FrozenEstimator(QuadraticDiscriminantAnalysis(...)))` | `CalibratedFrozenQDAClassifierCVSchema` |

For an ordinary or frozen LinearSVC with an explicit numeric label type, use
`CalibratedLinearSVCSchema[Label]` or `CalibratedFrozenLinearSVCSchema[Label]`.
Both support `Int`, `Int64`, `Float32`, and `Float64`. The schemas preserve
the child classifier's label type and reject a mismatched type when loading.
The aliases in the table select `Float64` and read existing archives.
Calibration's public targets, learned classes and predictions still use
Float64 and follow the integral-label bounds described above.

For LDA and QDA with Float32 features, use `CalibratedLDASchema[DType.float32]`
or `CalibratedQDASchema[DType.float32]`. For frozen bases, use
`CalibratedFrozenLDASchema[DType.float32]` or
`CalibratedFrozenQDASchema[DType.float32]`. With the default Float64 feature
dtype, these schemas read the archives written by the corresponding
`ClassifierCVSchema` aliases above.

For typed Naive Bayes adapters, use the corresponding schema below with the
base estimator's label domain and feature dtype.

| Base estimator | Ordinary adapter schema | Frozen adapter schema |
| --- | --- | --- |
| GaussianNB | `CalibratedGaussianNBSchema[D, dtype]` | `CalibratedFrozenGaussianNBSchema[D, dtype]` |
| MultinomialNB | `CalibratedMultinomialNBSchema[D, dtype]` | `CalibratedFrozenMultinomialNBSchema[D, dtype]` |
| ComplementNB | `CalibratedComplementNBSchema[D, dtype]` | `CalibratedFrozenComplementNBSchema[D, dtype]` |
| BernoulliNB | `CalibratedBernoulliNBSchema[D, dtype]` | `CalibratedFrozenBernoulliNBSchema[D, dtype]` |
| CategoricalNB | `CalibratedCategoricalNBSchema[D, dtype]` | `CalibratedFrozenCategoricalNBSchema[D, dtype]` |

`D` defaults to `IntListDomain` and also accepts `NumericDomain` with Int64,
Float32, or Float64 labels. `dtype` defaults to Float64 and also accepts Float32.
For example, use `CalibratedMultinomialNBSchema[NumericDomain[DType.int64], DType.float32]`
for the matching Int64-label, Float32-feature MultinomialNB adapter. The
stored base estimator and each fold carry the domain and feature dtype and
validate both at load time. The concrete Naive Bayes aliases in the first
table are compatible with their corresponding typed specializations. With
the default label domain and Float32 features, each classifier also has a
concrete `Float32ClassifierCVSchema` alias, such as
`CalibratedMultinomialNBFloat32ClassifierCVSchema`.

For `CalibratedStringClassifierCV`, use the matching schema with the base
estimator's feature dtype. These schemas store the ordered UTF-8 labels
alongside the calibration state so loading returns native string predictions.

| Base estimator | Ordinary schema | Frozen schema |
| --- | --- | --- |
| GaussianNB | `CalibratedStringGaussianNBSchema[dtype]` | `CalibratedFrozenStringGaussianNBSchema[dtype]` |
| MultinomialNB | `CalibratedStringMultinomialNBSchema[dtype]` | `CalibratedFrozenStringMultinomialNBSchema[dtype]` |
| ComplementNB | `CalibratedStringComplementNBSchema[dtype]` | `CalibratedFrozenStringComplementNBSchema[dtype]` |
| BernoulliNB | `CalibratedStringBernoulliNBSchema[dtype]` | `CalibratedFrozenStringBernoulliNBSchema[dtype]` |
| CategoricalNB | `CalibratedStringCategoricalNBSchema[dtype]` | `CalibratedFrozenStringCategoricalNBSchema[dtype]` |
| LDA | `CalibratedStringLDASchema[dtype]` | `CalibratedFrozenStringLDASchema[dtype]` |
| QDA | `CalibratedStringQDASchema[dtype]` | `CalibratedFrozenStringQDASchema[dtype]` |
| LinearSVC | `CalibratedStringLinearSVCSchema` | `CalibratedFrozenStringLinearSVCSchema` |
| SVC | `CalibratedStringSVCSchema` | `CalibratedFrozenStringSVCSchema` |

For Naive Bayes, LDA and QDA the feature dtype defaults to Float64 and can be
Float32. The SVM schemas use Float64 features. LDA, QDA, LinearSVC and SVC
keep their `List[String]` classes. Pass a `StringTarget` to the calibrator's
`fit` and read predictions as `StringTarget`. For example, call
`save_model[CalibratedStringGaussianNBSchema[]](model, "strings.moxie")`
and `load_model[CalibratedStringGaussianNBSchema[]]("strings.moxie")`
for a Float64 GaussianNB string calibrator.

```mojo
from moxie.calibration import CalibratedClassifierCV
from moxie.calibration_serialization import CalibratedClassifierCVSchema
from moxie.serialization import load_model, save_model

var model = CalibratedClassifierCV(method="isotonic", cv=3)
_ = model.fit(X, y)
save_model[CalibratedClassifierCVSchema](model, "calibrated.moxie")
var restored = load_model[CalibratedClassifierCVSchema]("calibrated.moxie")
var probabilities = restored.predict_proba(X)
```

For `CalibratedNumericClassifierCV`, choose a schema with the same label and
feature dtypes as the base estimator. The schemas default to Int64 labels and
Float64 features. Label dtypes also include Float32 and Float64, and feature
dtypes also include Float32. For example,
`CalibratedNumericGaussianNBSchema[DType.float32, DType.float32]` matches
`GaussianNB[NumericDomain[DType.float32], DType.float32]`.

| Base estimator | Ordinary schema | Frozen schema |
| --- | --- | --- |
| GaussianNB | `CalibratedNumericGaussianNBSchema` | `CalibratedFrozenNumericGaussianNBSchema` |
| MultinomialNB | `CalibratedNumericMultinomialNBSchema` | `CalibratedFrozenNumericMultinomialNBSchema` |
| ComplementNB | `CalibratedNumericComplementNBSchema` | `CalibratedFrozenNumericComplementNBSchema` |
| BernoulliNB | `CalibratedNumericBernoulliNBSchema` | `CalibratedFrozenNumericBernoulliNBSchema` |
| CategoricalNB | `CalibratedNumericCategoricalNBSchema` | `CalibratedFrozenNumericCategoricalNBSchema` |

The file retains the native class values, including adjacent Int64 and UInt64 labels
above `2**53`, and loading rebuilds each fold's mapping to those classes.
These schemas use numeric array targets. For default dtypes, pass
`CalibratedNumericGaussianNBSchema[]` to `save_model` and `load_model`.
For Boolean Naive Bayes labels, pass `DType.bool` as the label dtype.
The corresponding schema stores the class vector as Int64 codes 0 and 1
and restores it as a Boolean vector.
For Int8 and Int16 labels, the archive uses Int32 storage. UInt8 and UInt16
labels use UInt32 storage. Loading checks the stored values against the
declared label dtype's range and restores that dtype.

For a `CalibratedNumericClassifierCV` with native List targets, use the
matching schema below. Each schema restores `classes_`, `get_classes()` and
`predict()` with the base estimator's List element type.

| Base estimator | Ordinary schema | Frozen schema |
| --- | --- | --- |
| GaussianNB | `CalibratedListGaussianNBSchema[dtype]` | `CalibratedFrozenListGaussianNBSchema[dtype]` |
| MultinomialNB | `CalibratedListMultinomialNBSchema[dtype]` | `CalibratedFrozenListMultinomialNBSchema[dtype]` |
| ComplementNB | `CalibratedListComplementNBSchema[dtype]` | `CalibratedFrozenListComplementNBSchema[dtype]` |
| BernoulliNB | `CalibratedListBernoulliNBSchema[dtype]` | `CalibratedFrozenListBernoulliNBSchema[dtype]` |
| CategoricalNB | `CalibratedListCategoricalNBSchema[dtype]` | `CalibratedFrozenListCategoricalNBSchema[dtype]` |
| LinearDiscriminantAnalysis | `CalibratedListLDASchema[dtype]` | `CalibratedFrozenListLDASchema[dtype]` |
| QuadraticDiscriminantAnalysis | `CalibratedListQDASchema[dtype]` | `CalibratedFrozenListQDASchema[dtype]` |
| LinearSVC | `CalibratedNumericLinearSVCSchema[Label]` | `CalibratedFrozenNumericLinearSVCSchema[Label]` |
| SVC | `CalibratedNumericSVCSchema[Label]` | `CalibratedFrozenNumericSVCSchema[Label]` |
| NuSVC | `CalibratedNumericNuSVCSchema[Label]` | `CalibratedFrozenNumericNuSVCSchema[Label]` |

Naive Bayes, LDA and QDA List schemas use `List[Int]` and accept Float32 or
Float64 features. Their feature dtype defaults to Float64.
The discriminant comparison checks exact classes, predictions and accuracy
after restoration, including adjacent labels above `2**53`. Moxie uses
Float64 working values for the discriminant and sigmoid fits. The comparison
allows an absolute probability difference of `1e-4` for LDA and `5e-6` for
QDA against the Float32 reference, and `5e-7` for both against the Float64
reference. [Discriminant comparison](../../tests/calibration/check_discriminant_adapter.py)

The native List schemas for LinearSVC, SVC and NuSVC accept `Int`, `Int32`,
`Int64`, `UInt64`, `Float32`, `Float64` and `Scalar[DType.bool]` labels.
LinearSVC's List schemas default to `Int`. The SVC and NuSVC schemas default
to `Float64`.
Pass the label type to the schema when it differs from the default. For
example, load a Float32-label calibrator backed by LinearSVC with
`load_model[CalibratedNumericLinearSVCSchema[Float32]](path)`.

For an SVC archive, use the schema's `Model` alias to construct the exact
calibrator type expected by the locked compiler. The schema derives the label
dtype from `Label`. Use a built-in feature kernel and one-vs-rest scores for
multiclass calibration.

The NuSVC schemas use the same `Model` construction with `NuSVC[Label]()`
or a frozen fitted NuSVC. The
[NuSVC comparison](../../tests/calibration/check_nu_svc_adapter.py)
checks restored multiclass and frozen binary calibrators, including adjacent
Int64 labels above `2**53`.

```mojo
from moxie.calibration_serialization import CalibratedNumericSVCSchema
from moxie.serialization import load_model, save_model
from moxie.svm import SVC

comptime Schema = CalibratedNumericSVCSchema[Int64]
var model = Schema.Model(SVC[Int64](), cv=3)
_ = model.fit(X, labels)
save_model[Schema](model, "calibrated-svc.moxie")
var restored = load_model[Schema]("calibrated-svc.moxie")
```

The experimental schema stores current constructor settings, learned class
order and feature count, and every fitted estimator and calibrator for the
sigmoid, isotonic and temperature methods. Loading reconstructs independent
fitted state without refitting. Parameters changed after fit apply to the next
fit. Use the matching built-in adapter. Float32 GaussianNB schemas preserve
Float32 learned statistics and use the calibrator's Float64 response boundary.
Custom class readers have no
representation in the file. The LDA and QDA schemas require
`covariance_estimator=None`. For CategoricalNB, use `min_categories` for a
scalar minimum and `min_categories_values=List[Int]([4, 3, 5])` for
scikit-learn's per-feature minimum. Both settings are preserved in the
archive. The frozen LinearSVC, SVC, NuSVC, Naive Bayes, LDA and QDA schemas preserve the current
base snapshot and each fitted calibrator's snapshot, including when the base
was replaced after calibration. On load the snapshots are independent. Clone
still retains the restored frozen base and discards the calibration state.
See [native model files](../serialization.md) for format and load
limits.

## Limits and validation

Remaining gaps include sparse estimators, a common typed label-domain
contract, fit metadata routing in other parent estimators, and persistence for
other base estimators.
Temperature ensemble folds with missing training classes
are rejected explicitly.

From the Moxie root run `pixi run build`, `pixi run test`, and `pixi run parity`.
For calibration alone run `pixi run python tools/calibration_checks.py test`
and `pixi run python tools/calibration_checks.py parity`. Run the built example
with `builds/examples/calibration`.
Parity loads calibration and isotonic Python source from the recorded commit
and uses the pinned validation wheels for compiled kernels and dependencies.
It compares native output arrays against that reference, including weighted
and unweighted fitting, constant and extreme scores, duplicate scores, curve
boundaries, binary and multiclass outputs, ensemble modes, frozen adapters,
materialized splits, missing classes, default minority-class splits, and
explicit KFold and seeded shuffled KFold and StratifiedKFold. Production
classifier cases load GaussianNB, LDA, QDA and LogisticRegression from the
same revision and check binary and multiclass class order, predictions and
probabilities. The ordered-class adapter fixture checks weighted pooled
Float32 RidgeClassifier and ensemble GaussianProcessClassifier against the
same revision. It compares class order, predictions and accuracy exactly
and uses an absolute probability tolerance of `5e-6` for differences in
solver precision and sigmoid optimizer stopping criteria.
SVC, GaussianNB, MultinomialNB, ComplementNB, BernoulliNB,
CategoricalNB, LDA and QDA cases exercise native round trips for all three
calibration methods in ensemble and pooled modes. The weighted ComplementNB
cases use `norm=True`.
All five Naive Bayes classifiers have Float32 and Float64 round-trip cases
for ordinary and frozen adapters. Frozen SVC, Naive Bayes, LDA and QDA cases
cover binary and multiclass classification, all three methods, automatic pooled
calibration and explicit ensembles with sample weights. The SVC comparison
also exercises ordinary and frozen `List[Int64]` archives, and the archive
contract checks adjacent labels at and above `2**53`.
The Float32 Naive
Bayes oracle rounds inputs to Float32 and accumulates discrete counts in
Float64. For GaussianNB it fits with Float32 features and widens the responses
for calibration.
The Naive Bayes string-label fixture covers weighted sigmoid and isotonic
calibration with binary and multiclass targets, parallel folds and frozen
estimators. Class order, predictions and weighted accuracy compare exactly.
The probability tolerances are `1e-7` for sigmoid optimizer rounding and
`1e-12` for isotonic reduction rounding.
The weighted BernoulliNB cases use a nondefault binarization threshold.
The weighted CategoricalNB cases use per-feature category minima and query
categories reserved by those minima that were absent during training.
Restored probabilities match the original Mojo outputs exactly. Against
scikit-learn, the allowed difference is `5e-6 * (1 + abs(expected))` for solver
rounding. Default LinearSVC cases cover all three calibrators, weighted and
unweighted fitting, and every ensemble setting. Frozen production cases use
disjoint training and calibration data and check that cloning preserves fitted
state and that automatic ensemble selection fits one calibrator.
Weighted LinearSVC cases with Int64 and Float32 component labels check
positive-stride targets against scikit-learn. The native contract also checks
negative-stride targets, weighted scoring and fitted-state retention.
Float32 estimator cases cover all three calibration methods with both response
types, pooled and ensemble fitting, and weighted scores. The reference receives
Float32 features for default LinearSVC and features widened from Float32 for
GaussianNB. scikit-learn's GaussianNB selects its statistics dtype from `X`, so
its Float32 path can produce different calibrated probabilities. The frozen
Float32 cases use Float32 training, calibration, and query data in the reference
and widen the responses before applying the reference calibrator.
They cover weighted binary and multiclass calibration over GaussianNB
probabilities and decision scores from StandardScaler pipelines ending in
LDA or QDA. Class order and predictions compare exactly, and probabilities use
the family tolerance above. The native public test also checks column-major
features and negative-stride features and scores.
Additional checks compare Float32 and string-label curves and native display
statistics, labels and metadata with the reference. SVG structure and native
ownership/overlay behavior have separate contract tests.

Curve and isotonic comparisons allow `2e-12 * (1 + abs(expected))` for Float64
reduction/interpolation differences. Optimized sigmoid and temperature
probabilities allow `5e-6 * (1 + abs(expected))` because the optimizers and
stopping criteria differ. On the three-sample, large-score case, the reference
stops with a gradient near `6.1e-7`; an independent BFGS solve with `gtol=1e-12`
confirmed a probability difference of about `3.2e-6` from that result.
Production composition probabilities use the same `5e-6` bound to account for
differences in the underlying classifiers' solvers and reductions. Labels
compare exactly. Fixtures, tool versions, seed, command and results are
retained under ignored `builds/calibration-parity/`.
The Int64 GaussianNB cases also exercise the same labels as native `List[Int]`
targets, checking the class order, predictions and weighted score against the
same reference.

## Moxie integration

Moxie owns the implementations under `src/moxie/calibration.mojo` and
`src/moxie/_calibration_*.mojo`. Shared estimator contracts, validation, isotonic
regression and dependency assembly come from their current Moxie owners. The
retired sibling and its historical NuMojo archive are not build inputs. The
compatible Mojo 1.0.0 lock remains in Moxie; the parity environment is isolated
under `builds/calibration-oracle` and installs the exact versions in
`tests/calibration/requirements-parity.txt`.

`FrozenCalibrationEstimator(FrozenEstimator(adapter^))` bridges an existing
`CalibrationEstimator` to Moxie's frozen ownership contract. Its clone retains
the shared fitted handle, its fit checks fitted state without training, and
`is_frozen()` selects pooled calibration for `ensemble="auto"`. It forwards
the adapter's class metadata and preferred response. For a supported production
classifier, use `adapt_classifier(frozen)` directly.
Frozen parameter replacement retains Moxie's shallow parameter semantics.

The isolated consumer uses `adapt_classifier` with Moxie's production
LinearDiscriminantAnalysis and exercises all methods, ordinary and frozen
adapters, fluent generic dispatch, custom splits, failed-fit preservation,
calibration curves and SVG export.
