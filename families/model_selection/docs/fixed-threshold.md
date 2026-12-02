# FixedThresholdClassifier

```mojo
from moxie.frozen import FrozenEstimator
from moxie.linear_model import LogisticRegression
from moxie.model_selection import FixedThresholdClassifier

var classifier = LogisticRegression()
_ = classifier.fit(X_train, y_train)
var model = FixedThresholdClassifier(FrozenEstimator(classifier^), threshold=0.9)
var labels = model.predict(X_test)
```

The wrapper accepts an owned classifier and can predict immediately if it is
fitted. An explicit fit clones the constructor estimator and stores the result
in `estimator_`. The constructor estimator keeps its state. A frozen estimator's
clone preserves its shared fitted model, so fitting the wrapper with new binary
targets leaves the frozen model fitted on the original training data.

`threshold=None` means automatic. `response_method="auto"` selects probability
when the active classifier enables it, then decision function. For SVC and
NuSVC this follows the classifier’s `probability` setting through
`FrozenEstimator`, `Pipeline`, `GridSearchCV`, and `RandomizedSearchCV`.
With a refitted search, the winning classifier controls response selection.
An explicit response method is used as requested. The
automatic cutoff is 0.5 for probability and 0 for decision. Scores equal to
the cutoff predict the positive label. By default the second fitted class is
positive. To select the first class, pass its typed label, such as
`pos_label=Int64(-3)` for the default logistic regression label dtype. This
selects the first probability column or reverses the sign of the binary
decision score.

`classes_()` reads the ordered fitted labels and `get_n_features_in()` forwards
the estimator's learned width when that trait is available. Probability,
log probability and decision methods forward conditionally and retain the
estimator's output dtype and shape. `score` computes accuracy on the
thresholded predictions. The wrapper accepts typed `sample_weight` for fit
when the estimator implements weighted fit and accepts weights for accuracy.
To honor the wrapped classifier's fit requests, pass a typed dictionary
with `fit(X, y, metadata=weights_by_name)`. The classifier supplies the
requested names through its fit-weight request or router. This includes
aliases on a classifier such as GaussianNB and separate step aliases on a
wrapped Pipeline. The dictionary uses the classifier's routing weight type
for every value. Use `get_fit_weight_requests()` to inspect the requests.
Unconsumed keys raise a `TypeError`, and a standard `sample_weight` sent
to an unset request raises `UnsetMetadataPassedError`. The direct
`sample_weight=` overload accepts typed weights independently of requests.
Use the typed `FixedThresholdParams` from `get_params()` to clear an optional
setting. Named updates affect supplied parameters, and `set_params(estimator=...)`
replaces the constructor estimator. Like scikit-learn, the wrapper uses an
existing `estimator_` until another fit succeeds.

The wrapper uses `ClassifierClasses` in `moxie.base` for fitted class order.
It supports Float32 and Float64 features and responses. For numeric labels it
uses `NumericClassifierClasses` with Int64, Float32, or Float64 array targets
or `List[Int]`, `List[Int32]`, `List[Int64]`, `List[Float32]`, or
`List[Float64]` targets. For Boolean labels the same trait declares
`DType.bool`. The wrapper preserves `NDArray[DType.bool]` or
`List[Scalar[DType.bool]]` classes and predictions.
`LogisticRegression`, integer-label `LinearDiscriminantAnalysis`, and numeric
`LinearSVC` implement that capability. The default `LinearSVC()` accepts
`List[Float64]` labels, returns the same type from `classes_()` and `predict`,
and selects its decision function in automatic mode. Pass
`pos_label=Float64(...)` to select a specific class. The threshold wrappers
preserve `List[Int32]` classes and predictions, widening labels exactly to
Int64 only for shared metrics and fold splitting. Accuracy scoring
materializes Int64, Float32, and Float64 lists in their original dtype.
Fit checks floating-point lists for discrete binary labels through the same
validator as array targets.

With an explicit label specialization such as `LinearSVC[Float32]`, the locked
Mojo compiler needs the estimator's dtype expression for a supplied
`pos_label`.

```mojo
comptime SVC32 = LinearSVC[Float32]
var model = FixedThresholdClassifier(
    SVC32(), pos_label=rebind[Scalar[SVC32.ClassLabelDType]](Float32(-3)),
)
```

A classifier with `List[String]` targets, such as
`LinearDiscriminantAnalysis[L=String]`, accepts a String `pos_label` and
returns owned `List[String]` predictions. For example, pass
`pos_label=String("approved")` to select that fitted class.

The wrapper also preserves rank-one `StringTarget` classes and predictions for
`GaussianNB[StringDomain]` with Float32 or Float64 responses.

```mojo
from moxie.utils.multiclass import StringTarget
from moxie.model_selection import FixedThresholdClassifier
from moxie.naive_bayes import GaussianNB, StringDomain

var y_train = StringTarget(["rejected", "rejected", "approved", "approved"])
var weights: List[Float64] = [1.0, 1.0, 2.0, 2.0]
var model = FixedThresholdClassifier(
    GaussianNB[StringDomain](), threshold=0.8, pos_label=String("approved"),
)
var labels = model.fit(X_train, y_train, sample_weight=weights).predict(X_train)
var accuracy = model.score(X_train, y_train, sample_weight=weights^)
```

The wrapper follows the classifier's weight type. GaussianNB borrows a
`List[Float64]` for fit. For score, transfer the list into the optional weight
argument with `^` or pass `weights.copy()` to retain it. Score materializes one
Float64 weight vector for the shared accuracy metric.

To use an alias for the same fit, configure the wrapped estimator and pass
the dictionary by borrow.

```mojo
_ = model.estimator.set_fit_request(sample_weight="training_weight")
var weights_by_name: Dict[String, List[Float64]] = {"training_weight": [1.0, 1.0, 2.0, 2.0]}
_ = model.fit(X_train, y_train, metadata=weights_by_name)
```

`FrozenEstimator` forwards class-order capabilities. Clone preserves the
fitted state of a frozen constructor estimator and clones an ordinary
constructor estimator according to its usual unfitted-clone rule.

`tests/frozen/test_fixed_threshold.mojo` checks fitted state, clone and refit,
public method forwarding, invalid targets, thresholds and response selection.
`tests/frozen/compare_fixed_threshold.py` compares predictions and scores
exactly with the threshold classifier loaded from scikit-learn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. The GaussianNB and LinearSVC
cases load their classifier source from the same revision. The logistic
regression and LDA cases use the installed scikit-learn package for those
classifiers. The frozen gallery
compares the complete test-set predictions at a cutoff of 0.9 and the
delegated probabilities.
