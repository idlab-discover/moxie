# multiclass family interfaces

Implemented: [`OneVsRestClassifier`](one_vs_rest.md),
[`OneVsOneClassifier`](one_vs_one.md) and
[`OutputCodeClassifier`](output_code.md) for dense numeric or string
single-label targets. OvR also supports dense multilabel indicator targets.
It uses scikit-learn revision `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
Read [the shared contract](../interfaces.md) for typed parameter records,
in-place fit, associated array types, and other Mojo-specific differences.

## Public contracts

| Trait | Shared capabilities | Additional required methods |
| --- | --- | --- |
| `PairwiseInput` | Optional estimator capability | `pairwise_input(self) -> Bool`, current configuration |
| `MulticlassClassifier` | `ClassifierMixin` | Inherited only |
| `MulticlassDecision` | `MulticlassClassifier, DecisionFunction` | Inherited only |
| `MulticlassProbability` | `MulticlassClassifier, ProbabilityPredictor` | Inherited only |

All three wrappers implement `ClassifierClasses` for their built-in numeric
and string label domains. Use `get_classes()` to retrieve an owned, ordered
snapshot after fit, including through a parent pipeline. Numeric wrappers also
implement `NumericClassifierClasses` and preserve the label dtype. For
multilabel OvR the snapshot contains the ordered indicator column indices.
String wrappers expose `classes_` as `List[String]`, and the generic accessor
returns those values as a rank-one `StringTarget`.

<a id="binary-adapter-for-numeric-list-labels"></a>

<a id="binary-adapter-for-list-labels"></a>

## Binary adapter for native labels

```mojo
from moxie.multiclass import BinaryAdapter, OneVsRestClassifier
from moxie.svm import LinearSVC

var model = OneVsRestClassifier(BinaryAdapter(LinearSVC(random_state=0)))
_ = model.fit(X, y)
```

Moxie uses an explicit adapter where sklearn accepts a classifier's numeric
targets directly. `BinaryAdapter` infers the component's `List` of `Bool`,
`Scalar[DType.bool]`, `Int`, signed or unsigned 8-, 16-, 32- or 64-bit
integers, `Float32`, `Float64`, `String` or `moxie.dummy.Label`. It also
accepts rank-one `StringTarget` or `NDArray` with Boolean, signed or unsigned
8-, 16-, 32- or 64-bit integer, Float32 or Float64 elements.
It converts each rank-one Int64 component target to an owned native target and
converts the component's predictions back to a rank-one Int64 array. It
accepts 0/1 codes for class indicators and -1/+1 codes for signed output codes.
Boolean targets represent 0/1 as `False`/`True`. Boolean and unsigned integer
targets accept only 0/1. A `-1` in the target or incremental class declaration
raises before fitting or updating the component. These dtypes work with
probability-based OutputCode components such as GaussianNB, which use 0/1 codes.
Use `BinaryAdapter(LinearSVC[Bool]())` or `BinaryAdapter(LinearSVC[UInt8]())`
with OvR and OvO. For LinearSVC-based OutputCode with mixed code columns,
choose a signed code domain such as the default Float64.
The outer wrapper encodes and restores arbitrary supported labels, including
strings. Any class weights configured on the underlying estimator refer to
the binary codes.
For a component such as `LinearSVC[String]`, those codes are the strings
`"0"` and `"1"` for class indicators or `"-1"` and `"1"` for signed margins.
Lexicographic order gives the same class order as the numeric codes.
`BinaryAdapter(LinearSVC[Int8]())` passes those numeric codes as Int8
labels. Int16 and Int32 labels work the same way. The adapter exposes the
fitted classes and predictions as rank-one Int64 arrays.
With `BinaryAdapter(GaussianNB[NumericDomain[DType.float32]]())`, the
underlying GaussianNB receives rank-one Float32 targets and incremental class
declarations while features and probabilities use its default Float64 dtype.
Choose `NumericDomain[DType.int8]` for an Int8 array target or substitute
another supported dtype. The adapter preserves logical order when incoming
Int64 codes are strided.

The adapter borrows features and preserves response shape, precision and
class order. When the component implements `ClassifierClasses`, the adapter
implements `NumericClassifierClasses`. Its `get_classes()` returns an owned
rank-one Int64 array in the component's fitted order, matching the columns of
its probabilities. Before fit, the call raises the component's unfitted
error. For example, fitted GaussianNB components reached through the adapter
report `[0, 1]` after an OvR or OvO update, even if a batch omits one code.
It forwards decisions, probabilities and log probabilities when
the component provides those capabilities. It preserves the component's native
weight types for scoring and weighted batch fitting. Weighted fit and
`FitScoreMetadataRequestProvider` conformances are conditional on the component.
Configure requests on the inner estimator before wrapping it or through the
adapter's `estimator` field.
If the component implements `FitWeightRouter`, `BinaryAdapter` forwards all
of its fit-weight requests and converts only the target when a parent routes
metadata. This composition supplies separate weights to StandardScaler and
GaussianNB in each nonconstant OvR column.

```mojo
from moxie.multiclass import BinaryAdapter, OneVsRestClassifier
from moxie.naive_bayes import GaussianNB
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

var gaussian = GaussianNB()
_ = gaussian.set_fit_request(sample_weight="train")
var component = make_pipeline(StandardScaler(), gaussian^)
_ = component.transformer.set_fit_request(sample_weight="scale")
var model = OneVsRestClassifier(BinaryAdapter(component^))
_ = model.fit(X, y, metadata={"scale": scale_weights.copy(), "train": train_weights.copy()})
```

Both aliases use the pipeline's common weight type, `NDArray[DType.float64]`
with these defaults. A parent pipeline can route the same aliases alongside
its own fit-weight requests.

For an incremental classifier whose class declarations use the native target
type, the adapter also forwards `partial_fit`. Pass optional `classes` as
rank-one Int64 binary codes. The component validates the declared class set
and owns the update. The weighted overload takes the component's native
`PartialFitWeight` type. If the component exposes a partial-fit weight request,
the adapter forwards it for wrapper metadata routing.
The multiclass wrappers still require the corresponding dense input and
response types. `SVC`, `NuSVC`, and `LinearSVC` declare Float64 inputs for
generic composition. For example, use `BinaryAdapter(SVC[Int8]())` or
`BinaryAdapter(NuSVC[String]())` in any of the three wrappers. OutputCode
uses binary decision margins with signed -1/+1 codes. OvO forwards
`kernel="precomputed"` through the adapter and retains the training indices
for each class pair. With SVC or NuSVC, use OvR's `has_predict_proba()` to
check the [runtime capability](one_vs_rest.md#configured-probability-availability).
`BinaryAdapter(LinearDiscriminantAnalysis())` uses LDA's default native
`List[Int]` label type and preserves its decision and probability responses
for either feature dtype.
`BinaryAdapter(QuadraticDiscriminantAnalysis())` uses the same label
conversion. OvR and OvO fit QDA on 0/1 codes. OutputCode fits it on signed
-1/+1 codes and decodes its decision margins. The adapter preserves QDA's
Float32 or Float64 decision, probability and log-probability arrays.
Use `BinaryAdapter(GaussianNB())` with the default Float64 features and
`BinaryAdapter(GaussianNB[dtype=DType.float32]())` for Float32 features.
For a native string target component, use `BinaryAdapter(GaussianNB[StringDomain]())`
with `StringDomain` imported from `moxie.naive_bayes`. The adapter represents
binary labels and incremental class declarations as rank-one `StringTarget`
values, preserving the probability column order. The wrapper's outer target
domain is independent of this choice. Use
`BinaryAdapter(GaussianNB[NumericDomain[DType.bool]]())` to train the component
with a native Boolean array, or substitute `DType.uint8`, `DType.uint16`,
`DType.uint32`, or `DType.uint64` for an unsigned array. OvR and OvO can fit
incrementally with these label representations. For weighted updates, set the
request on the underlying GaussianNB with
`set_partial_fit_request(sample_weight=String("batch_weight"))` and pass the
batch's `List[Float64]` as `metadata["batch_weight"]` to the wrapper's
`partial_fit`. OvR forwards the batch weights to every component. OvO
selects the weights for the rows used by each pair. Both wrappers supply the
inner classes `[0, 1]`. OutputCode uses 0/1 codes and the positive-class
probabilities.

Use `BinaryAdapter(DummyClassifier())` for the single-output baseline with
Float64 features, or set the component's `dtype` to Float32. The adapter
converts binary codes to integer-valued `moxie.dummy.Label` values and
preserves the component's Float64 probabilities. If you use the
`constant` strategy, choose an integer constant from the inner codes.
OvR, OvO and OutputCode all use 0/1 for this probability-only component.
The fitted adapter exposes the Int64 codes through `get_classes()`. The
`dummy` production parity group checks their order against each fitted
scikit-learn DummyClassifier in all three wrappers.

Use `adapter.estimator` to inspect the underlying model, and use the adapter's
typed `get_params` and `set_params` to configure it. A fitted copy owns its
state independently, while `clone` returns an unfitted adapter.

## Discrete Naive Bayes components

```mojo
from moxie.multiclass import OneVsRestClassifier
from moxie.naive_bayes import MultinomialNB, NumericDomain

var model = OneVsRestClassifier(MultinomialNB[NumericDomain[DType.int64]]())
_ = model.fit(X, y)
```

`MultinomialNB`, `ComplementNB`, `BernoulliNB` and `CategoricalNB` use
the same direct composition with `NumericDomain[DType.int64]` for the inner
target. For Float32 features, supply `DType.float32` as the component's second
type parameter and as the wrapper's feature dtype. The outer target can
still use numeric or string labels. OvR, OvO and OutputCode train on 0/1
codes and use Float64 positive-class probabilities. OvR and OvO also expose
`partial_fit`. For incremental OvO with strings, Moxie constructs numeric
codes inside each pair. See [OvO string labels](one_vs_one.md#string-labels).

For `CategoricalNB`, set scalar or per-feature minimum category counts if a
category can be absent from a class pair's training rows. Each component
must support the category range used at inference.

## Logistic regression components

```mojo
from moxie.linear_model import LogisticRegression
from moxie.multiclass import OneVsRestClassifier

var model = OneVsRestClassifier(LogisticRegression())
_ = model.fit(X, y)
```

The component's default Int64 label dtype works directly. For an Int32
component target, use `BinaryAdapter(LogisticRegression[DType.float64, DType.int32]())`.
It passes the binary codes as a rank-one Int32 array in logical row order
and exposes predictions and fitted classes as Int64 arrays.
The wrapper handles the outer label domain, including strings. OvR and OvO
train on 0/1 codes, and OutputCode trains on -1/+1 codes and decodes the signed
margins. OvR also exposes probabilities. For Float32 features, select
`LogisticRegression[DType.float32]` and pass `DType.float32` as the wrapper's
feature dtype. The `logistic` production parity group covers all three
wrappers with the L-BFGS solver. The `logistic-int32-labels` group checks
the same compositions with the adapter and Int32 component labels.
For the default Float64 OvR constructor
and a comparison with a single multinomial model, see the
[multinomial comparison notebook](../../notebooks/linear_model/plot_logistic_multinomial.ipynb).

## Decision tree components

```mojo
from moxie.multiclass import OneVsRestClassifier
from moxie.tree import DecisionTreeClassifier

comptime Tree = DecisionTreeClassifier[DType.int64]
var model = OneVsRestClassifier[Tree, DType.float32](Tree(random_state=0))
_ = model.fit(X, y)
```

The tree's generic input type is Float32. Supply Float32 feature matrices
to fit and predict, converting at the boundary if needed. The wrapper owns
the outer label domain and fits the tree on rank-one Int64 binary codes.
The native tree returns one Float64 probability matrix per output. OvR,
OvO and OutputCode use column 1 of the single binary matrix. The `tree`
production parity group exercises all three wrappers with unrestricted
depth and `max_depth=2`.

## K-nearest neighbors components

```mojo
from numojo import NDArray
from moxie.multiclass import OneVsRestClassifier
from moxie.neighbors import KNeighborsClassifier

var model = OneVsRestClassifier(KNeighborsClassifier[Y=NDArray[DType.int64]](3))
_ = model.fit(X, y)
```

Select `Y=NDArray[DType.int64]` for the inner binary targets. The wrapper
handles encoding and decoding its own labels. For Float32 features, select
`KNeighborsClassifier[DType.float32, Y=NDArray[DType.int64]]` and the
corresponding wrapper feature dtype. KNN returns a list of probability
matrices, including for one output. Each wrapper extracts the positive-class
column from the single `(n_samples, 2)` Float64 matrix. A fitted component
copy retains its query state, and `clone` keeps the configuration for a new
fit. The KNN production parity group covers feature matrices, uniform and
distance weights, and all three wrappers.
For OvO with precomputed distances, use the same component with
`metric="precomputed"`. Fit takes the square training distance matrix and
prediction takes one column per original training row. The wrapper gathers
each class pair's distances and records the selected training rows in
`pairwise_indices_`. The `knn-precomputed` production parity group checks
these indices, decisions, predictions and scores against scikit-learn.

## Behavioral distinctions

One-vs-rest, one-vs-one and output-code wrappers clone component estimators. Available methods depend on wrapped estimator capabilities; probability and partial_fit are not universal.

Associated result types preserve estimator-specific shapes. A return value
that changes structure with a Boolean option needs a suitable tagged/optional
result type in the concrete implementation; an integer probe in the tests is
only a signature check. Constructors, fit metadata, learned fields and
estimator-specific overloads must be specified before implementing an algorithm.

## Reference sources

- Source: `../scikit-learn/sklearn/multiclass.py`.
- Guide and mathematical references: `../scikit-learn/doc/modules/multiclass.rst`.
- Shared contracts: `../scikit-learn/sklearn/base.py` and `doc/developers/develop.rst`.
- Tests: the corresponding `tests/multiclass/` directory or `sklearn/tests/test_<module>.py`
  in the local reference checkout.

The source inventory, exact reference revision, license link, and local source
links live in `docs/private/reference/`. Follow citations in the user guide and
class docstrings when implementing a concrete algorithm. Place specialized
sources and papers under `docs/private/<algorithm>/`; record revisions there.

## Reference classes to investigate

`OneVsRestClassifier`, `OneVsOneClassifier`, `OutputCodeClassifier`.

This roster is extracted from source class definitions, not a promise that all
names are public exports. Inspect `__all__`, module exports and inherited
methods before defining each concrete public estimator.
