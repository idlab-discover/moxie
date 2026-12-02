# Native Naive Bayes

`moxie.naive_bayes` implements five dense CPU classifiers in pure Mojo. Their
behavior follows the local scikit-learn `1.10.dev0` reference at
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`.

## Models and parameters

All constructor parameters are keyword-only. Constructors store configuration;
validation occurs during fitting. Each model has a corresponding typed
`<ModelName>Params` record.

| Model | Constructor defaults | Learned statistics |
| --- | --- | --- |
| `GaussianNB` | `priors=None`, `var_smoothing=1e-9` | `theta_`, `var_`, `epsilon_`, `class_prior_` |
| `MultinomialNB` | `alpha=1.0`, `alpha_values=None`, `force_alpha=True`, `fit_prior=True`, `class_prior=None` | `feature_count_`, `feature_log_prob_`, `class_log_prior_` |
| `ComplementNB` | Multinomial parameters plus `norm=False` | Same, plus `feature_all_` |
| `BernoulliNB` | `alpha=1.0`, `alpha_values=None`, `force_alpha=True`, `fit_prior=True`, `class_prior=None`, `binarize=0.0` | `feature_count_`, `feature_log_prob_`, `class_log_prior_` |
| `CategoricalNB` | `alpha=1.0`, `force_alpha=True`, `fit_prior=True`, `class_prior=None`, `min_categories=None` | `category_count_`, `n_categories_`, `feature_log_prob_`, `class_log_prior_` |

All models also expose `classes_`, `class_count_`, and `n_features_in_`.
Classes are sorted ascending, and probability columns follow that order.
For direct or generic access, `get_classes()` returns an owned copy in the
estimator's target representation and raises `NotFittedError` before fitting.
A pipeline ending in any of these classifiers exposes the same labels through
`pipe.classes_()`.
Statistics and probabilities use Float64. Before fitting, learned containers are
empty and `n_features_in_` is zero; the fitted-state query returns false.

Gaussian means and population variances are calculated per class using sample
weights. Incremental updates merge the sufficient statistics. Variance
smoothing follows the pinned reference, including its use of the current
batch's unweighted variance when updating `epsilon_`.

Multinomial models normalize smoothed feature counts. Bernoulli models model
both feature presence and absence; values strictly greater than `binarize`
become one. `binarize=None` passes input values through, so supply binary data.
Complement models use counts from the other classes and optionally normalize
their feature weights; like sklearn, their multi-class decision scores do not
add class priors. Categorical models allocate separate category counts for
each feature, growing those buffers during incremental fitting.

## Input and output types

The preserved List interface uses these types; array extensions follow below.

- `X`: rectangular, nonempty `List[List[Float64]]`, samples by features.
- `y` and `classes`: `List[Int]`, one class label per sample or class.
- `sample_weight`: `List[Float64]`, one weight per sample; fit and partial_fit
  also accept a Float64 scalar broadcast to every sample.
- `predict`: `List[Int]`, one predicted class per input row.
- Probability and joint-log-probability methods: `List[List[Float64]]`,
  samples by classes.
- Priors: `Optional[List[Float64]]`, in sorted class order.
- `alpha`: scalar Float64; `min_categories`: optional scalar Int. CategoricalNB
  also accepts `min_categories_values: Optional[List[Int]]` for per-feature minima.

`GaussianNB` also accepts boolean, integer and Float32/Float64 NDArrays, with
numeric NDArray and StringTarget labels through an explicit compile-time domain.
Its explicit `dtype` parameter selects Float32 or Float64 (default) statistics
and arithmetic. See the [Gaussian API](gaussian/api.md) for
signatures, shapes and Float32 examples.

`MultinomialNB` and `ComplementNB` (implemented in `moxie._nb_counts`) also
accept boolean, integer and Float32/Float64 `numojo.NDArray` matrices, including
strided views, for
`fit`, `partial_fit`, prediction and `score`. sklearn's array-valued `alpha` is
the native keyword `alpha_values`, an owned `(n_features,)` Float64 NDArray
that takes precedence over scalar `alpha`; `set_params(alpha=...)` clears it.
Their `class_count_` and `class_log_prior_` have shape `(C,)`. The
`feature_count_` and `feature_log_prob_` arrays have shape `(C,F)`, and
ComplementNB's `feature_all_` has shape `(F,)`. Read these Float64 NDArrays with
`.item(...)`. For NDArray queries, the probability, log probability and joint log
probability methods return Float64 NDArrays of shape `(n_samples, n_classes)`,
including for Float32 and integer features.
List queries return nested Lists and are converted to dense arrays internally.

`BernoulliNB` (implemented in `moxie._nb_bernoulli`) accepts boolean, integer
and Float32/Float64 NDArrays for all fit, partial_fit, prediction and score methods. Inputs can have
valid strides and offsets. Array prediction probabilities are Float64 NDArrays
of shape `(n_samples, n_classes)`; List inputs retain List probability outputs.
The default target domain uses List[Int]; fit and partial_fit accept a Float64
scalar or List[Float64] weights. Pass `sample_weight=weights.copy()` for a List
on array overloads.

Bernoulli learned `class_count_` and `class_log_prior_` are Float64 NDArrays of
shape `(C,)`. Its `feature_count_` and `feature_log_prob_` have shape `(C,F)`
and the same dtype. Use `.item(c)` or `.item(c, f)` with either input interface.
The constructor and `BernoulliNBParams` also accept `alpha_values`, an owned
rank-one Float64 NDArray of length `n_features`.
It takes precedence over scalar `alpha`; `set_params(alpha=...)` clears it.
Clone, copy and parameter records own independent vector storage. The original
five positional `BernoulliNBParams` arguments remain valid; the optional vector
is appended. Construction can raise on allocation.

Vector smoothing uses `(feature_count_[c,f] + alpha_values[f]) /
(class_count_[c] + 2 * alpha_values[f])`, including when class and feature counts
differ. This intentionally corrects a bug in the pinned scikit-learn revision:
its vector path adds `(n_classes,)` counts to `(n_features,)` alpha before
reshaping, causing broadcast errors or class-indexed denominators. Vector
fixtures therefore compare against separate scalar-alpha scikit-learn fits for
each feature, then scikit-learn's joint likelihood and normalization. Scalar
behavior remains reference-compatible.

Counts widen Float32 input to Float64 after thresholding. Floating threshold
comparisons use the floating input dtype, matching
NumPy's scalar comparison semantics. `binarize=None` preserves input values;
no extra binary-value restriction is imposed. No caller array aliases are kept.

```mojo
import numojo as nm
from numojo import Shape, Item
from moxie.naive_bayes import BernoulliNB

var X = nm.zeros[DType.float32](Shape(2, 2))
X[Item(0, 0)] = 1.0
X[Item(1, 1)] = 1.0
var smoothing = nm.zeros[DType.float64](Shape(2))
smoothing[Item(0)] = 0.25
smoothing[Item(1)] = 2.0
var model = BernoulliNB(alpha_values=smoothing^)
model.fit(X, List[Int]([1, 2]))
var probabilities = model.predict_proba(X)
print(probabilities.item(0, 0))
```

Multinomial and complement training inputs must be nonnegative. Categorical
inputs are integer, boolean or finite Float32/Float64 values. Floating values
truncate toward zero before checking nonnegativity, matching sklearn (so -0.9
becomes category zero). Converted values must fit an Int; each
feature uses category codes starting at zero. A category can be predicted if
its slot was allocated during fitting, including through `min_categories`.
An out-of-range category raises a descriptive error.

`theta_`, `var_`, and discrete feature counts are classes by features.
Categorical `category_count_` and `feature_log_prob_` are `List[NDArray[float64]]`:
one `(n_classes, allocated_categories)` array per feature. Read a count with
`model.category_count_[feature].item(class_index, category_index)`. As in the pinned source, categorical
`n_categories_` describes the latest batch's inferred counts (including the
configured minimum); previously allocated category buffers do not shrink.

## Categorical arrays and typed labels

`CategoricalNB` accepts boolean, integer and Float32/Float64 NDArray features
for fitting, incremental
updates, prediction and scoring, including strided views. List features remain
supported. Its `class_count_` and `class_log_prior_` are Float64 NDArrays of shape
`(n_classes,)`. Category counts and feature log probabilities use one independently
owned Float64 array per feature. `n_categories_` is an Int64 NDArray of shape
`(n_features,)`. Read each learned vector with `.item(index)`. Array probability
outputs are Float64 NDArrays `(n_samples, n_classes)`; List features produce List
probabilities. Construction can raise on allocation.

All five classifiers accept an optional compile-time class domain and reuse
Moxie's shared label encoders:

| Domain | `y`, `classes`, `classes_`, and `predict` result |
| --- | --- |
| Default (`IntListDomain`) | `List[Int]` |
| `NumericDomain[DType.bool]` | Boolean NDArray, with false before true in fitted classes |
| `NumericDomain[dtype]` with a signed or unsigned 8-, 16-, 32- or 64-bit integer dtype | NDArray of that dtype, preserving integer identity and ordering, including UInt64 values above the Int64 range |
| `NumericDomain[DType.float32]` or `NumericDomain[DType.float64]` | NDArray of the selected dtype, with finite integral labels |
| `StringDomain` | `moxie.utils.multiclass.StringTarget` |

```mojo
from moxie.naive_bayes import CategoricalNB, StringDomain
from moxie.utils.multiclass import StringTarget

var X: List[List[Float64]] = [[0.0, 1.0], [1.0, 0.0]]
var y = StringTarget(["cat", "dog"])
var model = CategoricalNB[StringDomain]()
model.fit(X, y)
print(model.predict(X).get(0))
```

Use `ModelName()` for default List[Int] targets and `ModelName[]` in concrete
type annotations. Label domains are constructor type parameters, not fit-time
dtype inference. This native interface difference is checked by contract tests.
Numeric and string targets may be vectors or single-column matrices of shape
`(n_samples, 1)`. Explicit `partial_fit` classes accept the same two shapes.
Fitted classes and predictions are always vectors. Both input shapes are native
forms, so a single column produces no Python `DataConversionWarning`. Numeric
views use their logical strides and offset. Targets must match the feature row
count. Continuous, nonfinite and multi-column targets raise. Strings sort
lexicographically without Unicode normalization. First-call classes may contain
absent labels. GaussianNB rejects training labels outside the supplied or
fitted classes. The discrete
classifiers use scikit-learn's incremental encoding described below. Unknown
score labels count as incorrect for all five classifiers.
Inputs and class domains are not retained as mutable caller aliases. Copying a
fitted estimator copies its domain and numerical state; cloning is unfitted.

Choose `GaussianNB[NumericDomain[DType.bool]]()` (or the same domain on
any discrete classifier) to preserve Boolean predictions and class metadata
through a dense Pipeline. For native archives, use the corresponding
`ModelSchema` specialization with the same domain. The focused
[Boolean target comparison](../../tests/naive_bayes/check_boolean_labels.py)
checks exact labels and class order against scikit-learn, and probabilities
within `1e-12 + 1e-12 * abs(expected)` for floating-point rounding.

After assembling the current dependencies, run this comparison in the pinned
reference environment.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps \
  tests/naive_bayes/test_boolean_labels.mojo -o builds/nb-boolean-labels
python tests/naive_bayes/check_boolean_labels.py builds/nb-boolean-labels
```

The single-column comparison covers fit, incremental updates and weighted score
for all five classifiers with Boolean and string labels, including two dense
Pipelines. It checks exact class order and predictions and uses absolute and
relative tolerances of `1e-12` for probability rounding.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps \
  tests/naive_bayes/test_column_targets.mojo -o builds/nb-column-targets
python tests/naive_bayes/check_column_targets.py builds/nb-column-targets
```

The integer comparison covers every added integer dtype, all five classifiers
with adjacent UInt64 labels near the maximum value, and a UInt64 Pipeline.
Use the same `NumericDomain[dtype]` in native archive schemas. Archives
preserve the class dtype and values. The smaller integer types use range-checked
32-bit scalar fields in the archive manifest.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps \
  tests/naive_bayes/test_integer_labels.mojo -o builds/nb-integer-labels
python tests/naive_bayes/check_integer_labels.py builds/nb-integer-labels
```

Feature codes for CategoricalNB are already encoded nonnegative indices, not
raw string columns or Moxie `CategoricalColumn` objects. Fractional floating
feature values truncate toward zero, as sklearn's `dtype="int"` validation does
(see the behavior table below). Missing categories are not accepted.

## Fitting and prediction

All five implement `NaiveBayesClassifier` and `WeightedSupervisedEstimator`:

```mojo
var model = MultinomialNB()
model.fit(X, y)
model.fit(X, y, sample_weight=weights)
var labels = model.predict(X)
var probabilities = model.predict_proba(X)
var log_probabilities = model.predict_log_proba(X)
var joint = model.predict_joint_log_proba(X)
var accuracy = model.score(X, y)
var weighted_accuracy = model.score(X, y, sample_weight=weights.copy())
```

Score is weighted or unweighted classification accuracy. Inference rejects
unfitted state, nonfinite input, and changed feature counts. Probabilities use
log-sum-exp normalization to avoid exponentiating large joint likelihoods.

The first `partial_fit` requires the complete class set, including classes
absent from that batch. Later calls preserve it; supplied class lists must
match after sorting and deduplication. GaussianNB rejects unknown target labels.
The discrete classifiers follow the [incremental encoding rules](#supported-scope-and-numerical-behavior).

```mojo
var model = GaussianNB()
var classes: List[Int] = [0, 1]
model.partial_fit(X_first, y_first, classes=classes^)
model.partial_fit(X_next, y_next, sample_weight=weights)
```

A normal `fit` replaces learned state. Failed fit/partial-fit calls preserve
the previous fitted model. Incremental updates copy existing state before
committing, favoring clear ownership over minimal allocation in this first
implementation.

## Integer/boolean features and scalar weights

All five models accept `NDArray` features with dtype `bool`, signed or unsigned
8-, 16-, 32- or 64-bit integers, `float32`, or `float64`, including valid strided
and offset views. Input storage is preserved; statistics and arithmetic widen
to Float64. Large integer values can therefore round during floating arithmetic.
Float16, BFloat16 and complex features are outside this contract. Targets retain
the separate label-domain restrictions above. Integer/bool Bernoulli features
are promoted to Float64 for comparison with floating `binarize` thresholds.

Both List and array `fit`/`partial_fit` overloads accept a Float64 scalar:

```mojo
model.fit(X, y, sample_weight=2.5)
model.partial_fit(X_next, y_next, sample_weight=0.5)
```

This broadcasts one weight per row through the existing validated weight path.
Scalar weights must be finite and nonzero.
Invalid weights leave learned state unchanged. As elsewhere in the native API,
convert numeric variables of other types explicitly with `Float64(weight)`.
`score` still takes optional List weights, matching the reference metric's
vector-weight interface. The generic weighted-estimator trait continues to use
`List[Float64]`; scalar fitting is an additional concrete overload.

## Configuration and ownership

`get_params(deep=True)` returns an independently owned parameter record;
`set_params(params)` replaces constructor configuration. Named partial updates
are also available, for example `model.set_params(alpha=0.5)`. Parameters are
not automatically refitted. Use a new fit after changing a training parameter.

For optional parameters, named updates use nested `Optional`: the outer
`None` leaves the parameter unchanged, while an explicitly present inner
`None` clears it. Editing a typed record is often simpler:

```mojo
var params = model.get_params()
params.class_prior = None
model.set_params(params)
```

`clone(model)` returns an unfitted model with independent configuration;
`model.copy()` copies fitted statistics as well. Optional list arguments
require explicit ownership in Mojo, e.g. `priors=prior.copy()` or
`classes=classes^`. Fits, incremental updates and parameter updates return a mutable reference
to the same estimator, following the [shared native contract](../interfaces.md).

## Composition with other Moxie families

- `clone`, fitted `copy()` and `get_params`/`set_params` follow the shared
  contract above.
- `make_pipeline(StandardScaler(), GaussianNB())` takes a Float64 NDArray and
  returns NDArray probabilities. For a Float32 pipeline use
  `StandardScaler[DType.float32]()` and `GaussianNB[dtype=DType.float32]()`.
  The scaler output must match the estimator's compile-time `Input` type.
  Direct Gaussian calls also accept Lists and other supported NDArray dtypes.
  The [classifier comparison notebook](../../notebooks/pipeline/plot_classifier_comparison.ipynb)
  checks the Float64 pipeline on three gallery datasets and their decision grids.
- All four discrete classifiers use `NDArray[dtype]` as their trait input,
  with Float64 by default. For example,
  `make_pipeline(MinMaxScaler(), MultinomialNB())` consumes Float64 arrays.
  For a Float32 transformer, use the matching classifier specialization,
  such as `BernoulliNB[dtype=DType.float32]()`. Array probabilities and
  count statistics use Float64. Transformer outputs must satisfy the
  classifier's feature requirements, including valid category codes after
  integer conversion for CategoricalNB.
- Direct discrete-classifier calls accept Lists and arrays of all supported
  feature dtypes. List queries produce nested List probabilities. Direct
  array overloads infer the dtype from `X`. Use `input_dtype` when naming
  that method parameter explicitly.
- All five classifiers expose ordered, owned classes through
  `ClassifierClasses`. With the default `IntListDomain` or a
  `NumericDomain`, they also implement `NumericClassifierClasses`.
  Generic callers can use `E.ClassLabelDType` to select a scalar label in
  the declared dtype. The default domain declares Int64 and still returns
  `List[Int]` from `get_classes()`. Numeric array domains retain their label
  dtype independently of the feature dtype. `StringDomain` retains
  `ClassifierClasses` and returns a `StringTarget`.
- `moxie.model_selection.learning_curve` (like the other CV helpers built on
  the same trait) takes an explicit `CVAdapter` / `TypedScorer`; `GaussianNB` with
  `exploit_incremental_learning=True` drives `partial_fit` through an
  `IncrementalCVAdapter`. See `notebooks/naive_bayes/plot_learning_curve.ipynb`.
- `moxie.calibration.adapt_classifier` wraps all five Naive Bayes classifiers
  with Float32 or Float64 trait inputs and either the default integer label
  domain or `NumericDomain` with Boolean, signed or unsigned integer, Float32,
  or Float64 labels. For example, use
  `CalibratedClassifierCV(adapt_classifier(GaussianNB[NumericDomain[DType.float64]]()), cv=2)`.
  Calibration takes a Float64 vector or single-column array of integral labels
  in the range ±(2⁵³ − 1). It converts targets to the estimator's label representation
  and rejects values outside an integer domain's range or values that would
  round in a Float32 label domain. It converts
  features to the classifier's dtype and forwards optional weights. Calibrated
  probabilities are Float64 in fitted class order. Pass a fitted `FrozenEstimator`
  handle to calibrate on separate data while preserving its fitted state.
  A fitted numeric Pipeline ending in any of these classifiers also works
  with `adapt_classifier(FrozenEstimator(pipeline^))` through its forwarded
  class metadata.
  See [the calibration contract](../calibration/family.md#classifier-adapter).
- For Boolean, signed or unsigned 8-, 16-, 32-, and 64-bit integer, Float32,
  and Float64 label domains, pass a Naive Bayes
  classifier or a Pipeline ending in one to
  `moxie.calibration.make_numeric_calibrator` to keep its native label container
  and dtype. For example, a Pipeline ending in
  `MultinomialNB[NumericDomain[DType.float32], DType.float32]()` accepts
  Float32 label vectors or single-column arrays and returns Float32 class and
  prediction vectors. Its calibrator returns Float64 probabilities. With `NumericDomain[DType.bool]`,
  the native calibrator accepts Boolean label arrays and returns Boolean
  classes and predictions. The native path also preserves adjacent UInt64
  classes near the type maximum through fitting and native model archives.
  Use the typed metadata dictionary to route
  independent classifier and calibration weights.
- For a `StringDomain` classifier, construct
  `CalibratedStringClassifierCV(GaussianNB[StringDomain](), cv=2)` from
  `moxie.calibration`. The same constructor accepts the other four classifiers
  and their fitted `FrozenEstimator` handles. Fit or score with a vector or
  single-column `StringTarget`. Both `predict` and `get_classes()` return
  rank-one `StringTarget` values, and the Float64 probability columns follow
  lexicographic class order.

### Dense text classification

Use the text vectorizers from `moxie.feature_extraction.text` as Pipeline
prefixes. The default `CountVectorizer` returns Int64 counts, so specialize
the classifier's feature dtype to match. The label dtype is independent.

```mojo
from moxie.feature_extraction.text import CountVectorizer, TfidfTransformer
from moxie.naive_bayes import ComplementNB, MultinomialNB, NumericDomain
from moxie.pipeline import make_pipeline

comptime Labels = NumericDomain[DType.int64]

var counts = make_pipeline(CountVectorizer(), MultinomialNB[Labels, DType.int64]())
var tfidf = make_pipeline(
    CountVectorizer(), TfidfTransformer[DType.int64](), ComplementNB[Labels](),
)
```

Both pipelines take a `List[String]` of documents and an Int64 label array in
`fit`. Integer counts become Float64 after TF–IDF weighting, so the terminal
`ComplementNB` uses its default feature dtype. `make_pipeline(TfidfVectorizer(),
ComplementNB[Labels]())` combines the two text steps with the same default
weighting. The classifiers expose Float64 probability arrays in fitted class
order. Pass terminal sample weights as a `List[Float64]`, either directly to
`fit` or by a requested alias in the metadata dictionary.

The focused differential check uses weighted document counts and TF–IDF,
including an unseen query document. It checks class order and predictions
exactly and allows `1e-13` absolute probability error for rounding from
dense versus sparse reductions and log normalization.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/compose/support \
  tests/naive_bayes/composition/test_text_pipeline.mojo -o builds/nb-text-pipeline
"${SKLEARN_PYTHON:-builds/naive-bayes-reference-env/bin/python}" \
  tests/naive_bayes/composition/text_pipeline_parity.py builds/nb-text-pipeline
```

#### Grid search on raw documents

The [runnable text search](../../tests/naive_bayes/composition/test_text_grid.mojo)
uses `GridSearchCV` with `TfidfVectorizer` and `ComplementNB`. Pass documents
directly to search so each stratified training fold learns its own vocabulary
and IDF weights. Search refits the winning configuration on all training
documents and exposes `predict`, `predict_proba`, and `classes_()`.

The example implements the public `SearchAdapter` contract for raw document
lists, Int64 label arrays, and Naive Bayes' optional `List[Float64]` weights.
It uses the model-selection row selector for every sample-aligned input.
A typed `Variant` holds the mixed grid values, and the adapter applies them
to the Pipeline's typed parameter record. Fit weights go to `fit_metadata`.
Pass a separate weight list to `score_metadata` when fold scoring needs weights.

The check compares 32 candidates across three folds, then repeats the search
with fit weights. Candidate order, fold scores, ranks, winner, class order
and predictions compare exactly. Refitted probabilities allow an absolute
error of `1e-13` for dense and sparse reduction rounding.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/compose/support \
  -I tests/naive_bayes/composition \
  tests/naive_bayes/composition/test_text_grid.mojo -o builds/nb-text-grid
"${SKLEARN_PYTHON:-builds/naive-bayes-reference-env/bin/python}" \
  tests/naive_bayes/composition/text_grid_parity.py builds/nb-text-grid
```

#### Randomized search on 20 Newsgroups

The [20 Newsgroups runner](../../tests/naive_bayes/composition/test_text_randomized.mojo)
uses the same adapter with `RandomizedSearchCV`. It evaluates 40 candidates
from the scikit-learn gallery parameter space with seed 0 and five stratified
folds. The vectorizer learns vocabulary and IDF on each training fold. Search
refits the winner on all 857 training documents and scores the 570 test documents
from `alt.atheism` and `talk.religion.misc`.

The comparison script uses the pinned scikit-learn loader to cache the dataset
and prepare UTF-8 input for the native runner. The first invocation downloads
the archive. The runner accepts one label and document per line, separated by
a tab. The script substitutes spaces for tabs and line breaks inside documents
so the default word analyzer sees the same token boundaries. It compares the
native output with scikit-learn on the original text. The runner fits and scores
serially with dense features. Its result includes held-out scores and
predictions as well as the candidate settings and fold statistics.

Candidate order, individual fold scores, ranks, winning index, vocabulary size,
class order and held-out predictions compare exactly. The check allows
`1e-15` relative error for the decimal alpha grid, `2e-16` absolute error for
fold aggregates and `1e-11` for probabilities after dense and sparse reductions.

```sh
mojo build -O3 --fp-mode=contract=off -I builds/deps -I tests/compose/support \
  -I tests/naive_bayes/composition \
  tests/naive_bayes/composition/test_text_randomized.mojo -o builds/nb-text-randomized
"${SKLEARN_PYTHON:-builds/naive-bayes-reference-env/bin/python}" \
  tests/naive_bayes/composition/text_randomized_parity.py \
  builds/nb-text-randomized builds/20newsgroups
```

#### Document classification on 20 Newsgroups

The [document classification runner](../../tests/naive_bayes/composition/test_text_document_classification.mojo)
reproduces the gallery's ComplementNB run after removing headers, footers and
quotes. It fits on 2,034 documents across four categories and evaluates on all
1,353 held-out documents. The native Pipeline takes a `List[String]` and an
Int64 label array. Its TF–IDF step produces a dense Float64 array, and the
classifier returns Int64 predictions and Float64 probabilities in fitted
class order.

```mojo
var classifier = make_pipeline(
    TfidfVectorizer(
        sublinear_tf=True, max_df=Float64(0.5), min_df=5, stop_words=String("english"),
    ),
    ComplementNB[NumericDomain[DType.int64]](alpha=0.1),
)
```

The pinned comparison checks vocabulary and class order, all held-out
predictions, and accuracy exactly. It allows `1e-11` absolute probability
error for rounding from dense and sparse reductions.

```sh
mojo build -O3 --fp-mode=contract=off -I builds/deps -I tests/compose/support \
  -I tests/naive_bayes/composition \
  tests/naive_bayes/composition/test_text_document_classification.mojo \
  -o builds/nb-text-document-classification
"${SKLEARN_PYTHON:-builds/naive-bayes-reference-env/bin/python}" \
  tests/naive_bayes/composition/text_document_classification_parity.py \
  builds/nb-text-document-classification builds/20newsgroups
```

## Named dense inputs

All five classifiers accept an owned [ColumnTable](../compose/named-columns.md)
for `fit`, `partial_fit`, prediction and `score`. A table can hold a Float32 or
Float64 matrix and individually added numeric or Boolean columns. When it
contains individually added columns, the estimator reads them in schema order
into a dense matrix of the table's dtype. Choose Float64 table storage to avoid
Float32 rounding of added values. Raw string and categorical columns require
numeric preprocessing before use. The probability methods return the same
dense arrays as they do for NDArray queries.

```mojo
from moxie.compose import ColumnTable
from moxie.naive_bayes import MultinomialNB

var table = ColumnTable(X, ["page_views", "clicks"])
var model = MultinomialNB()
_ = model.fit(table, y)
var probabilities = model.predict_proba(table)
```

An ordinary named fit or the first successful named incremental update
records the column names in order in `feature_names_in_`
(`Optional[List[String]]`). Subsequent named predictions, scores and updates
check the names and order when the model has learned names. An array or List
refit clears them. Incremental updates preserve the first batch's naming
state, and failed calls preserve fitted state. A fitted copy owns its names
and a clone starts unfitted. When only one side carries names, validation uses
column positions and emits no Python warning.

With the classes request unset, named fitted models use native state version 3
with sample-weight requests followed by the ordered feature names. Unnamed
models use version 1 with unset weight requests or version 2 with configured
weight requests. A history of negative weights selects version 4, which stores
weight requests and optional feature names and allows signed or nonfinite
learned statistics. A configured classes request selects version 5. Ordinary
fit starts a new weight history. The schemas validate name count and uniqueness
on save and load.

After assembling the current dependencies, build the discrete named-input
contract and use the pinned scikit-learn Python environment with pandas:

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps \
  tests/naive_bayes/test_discrete_named.mojo -o builds/nb-discrete-named
python tests/naive_bayes/check_discrete_named.py builds/nb-discrete-named
```

The oracle uses a pandas DataFrame with Int64 and Float64 columns. It
compares feature names and predictions exactly, probabilities and log scores
within `1e-12 + 1e-12 * abs(expected)` for floating-point rounding, and
weighted accuracy within `1e-15`. See the
[Gaussian named-input comparison](gaussian/api.md#named-dense-inputs) for its
focused commands.

## Sample-weight requests

Each classifier provides fluent `set_fit_request`, `set_partial_fit_request`,
and `set_score_request` methods. The optional `sample_weight` keyword and
the incremental `classes` keyword use the
[shared request states](../interfaces.md#sample-weight-requests). Requests
start unset (`None`). Use `True` to request the standard key, `False` to decline
it, or a string to request an alias. Omitting a keyword keeps its current
request. Direct calls accept explicit classes and weights in every request
state.

```mojo
var model = GaussianNB()
_ = model.set_fit_request(sample_weight="training_weight").set_partial_fit_request(
    classes="class_set", sample_weight=True,
).set_score_request(sample_weight=False)
var fit_and_score = model.get_metadata_routing()
var update_weights = model.get_partial_fit_request()
var update_classes = model.get_partial_fit_classes_request()
```

The accessors return independently owned snapshots, including before fit.
In a Pipeline with StandardScaler and Naive Bayes, the two steps can request
the same fit weights or use separate aliases. Pass both values as arrays in
the scaler's dtype to `pipe.fit(X, y, metadata=...)`. The pipeline converts
the classifier's vector to its native `List[Float64]`. The
[Pipeline routing contract](../pipeline/sequential.md#fit-sample-weight-requests)
shows how to configure the aliases. The
[weighted Pipeline parity check](../../tests/pipeline/naive_bayes_fit_metadata_parity.py)
compares the scaler's fitted means, class counts, predictions and probabilities
against pinned scikit-learn in both dtypes.

`NaiveBayesMetadataRequestProvider` combines the shared fit/score weight,
incremental weight, and incremental classes provider traits. A parent owns
incoming key validation and resolves each request with `request.route(metadata)`.
The dictionaries carry the model's class and weight types. All five models
implement `WeightedIncrementalClassifier` with their native label domain for
`Classes` and `List[Float64]` for `PartialFitWeight`. A generic parent can pass
both resolved values to the same dense `partial_fit` overload.

Fit, incremental updates, fitted copies and unfitted clones retain the
request settings. Native archives with a configured classes request use state
version 5. This version stores the classes request alongside the weight
requests and can also carry feature names and signed-weight state. Earlier
versions load with the classes request unset and still write the same bytes
when that request is unset.

After assembling the current dependencies, build the focused request contract
and run the comparison in the pinned reference environment.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps \
  tests/naive_bayes/test_metadata_requests.mojo -o builds/nb-metadata-requests
python tests/naive_bayes/check_metadata_requests.py builds/nb-metadata-requests
```

The comparison checks first and subsequent updates with routed classes and
weights, fit counts, and scores for all five classifiers.

## Supported scope and numerical behavior

This is a dense implementation of all five algorithms, not completion of the
whole-family compatibility mission. Unsupported native inputs are sparse
matrices and multioutput targets. CategoricalNB accepts only scalar `alpha`,
as in the reference (its `_parameter_constraints` reject array-like alpha).
All five classifiers support numeric NDArray and string target domains, and
boolean, integer and Float32/Float64 dense feature arrays.
See [named dense inputs](#named-dense-inputs) for the `ColumnTable` API.

Fit and incremental fit accept finite signed weights, including batches that
sum to zero. They reject all-zero batches. Signed weights can produce negative
counts or variances and nonfinite probabilities. GaussianNB skips the moment
update for a weighted class batch whose absolute mass is at most `1e-8`, while
still adding that mass to the class count. Float32 GaussianNB validates that
weights remain finite and at least one remains nonzero after conversion.
Weighted accuracy uses the signed sum of correct weights divided by the sum of
all weights. A zero denominator raises a Mojo `Error` with a
`ZeroDivisionError` prefix. Explicit priors must be finite.
Gaussian priors must be nonnegative and sum to one. Discrete classifiers log
each prior as supplied, producing a NaN for a negative entry without emitting
NumPy's runtime warning. A native archive preserves the learned NaN even if
the configured prior has since changed.

`force_alpha=False` floors each scalar or vector alpha entry to `1e-10`.
All four discrete classifiers record one `moxie.warnings.FitWarning` in
`fit_warnings` when an entry is floored. The record has category
`UserWarning` and the pinned scikit-learn message. Each successful `fit` or
`partial_fit` replaces the list. Failed calls preserve it, fitted copies own
their records, and unfitted clones start with an empty list. Read the list on
the fitted estimator or pipeline child. `force_alpha=True` preserves zero alpha.
Degenerate likelihoods can consequently produce infinities or NaNs, just as
in sklearn; these are not replaced by fabricated uniform probabilities.
Normalization follows `scipy.special.logsumexp`: a row whose maximum is
`+inf` yields NaN at that entry and `-inf` elsewhere.

The differential checks use `atol=1e-7`, `rtol=1e-7` for floating results,
exact class predictions and shapes, and explicit NaN/infinity checks.
Logarithms and exponentials use Numax `core.libm` (fdlibm transcriptions, at
most one ulp from glibc), not Mojo 1.0's `std.math` versions, whose Float64
`log` was measured up to ~2e7 ulp off and flipped a ComplementNB tie. The
tolerance covers remaining one-ulp libm differences and summation order
(sklearn's dot products use OpenBLAS). Bitwise equality with sklearn is not
promised; near-tied predictions at extreme scales may still differ.

## Validation and references

`pixi run test` includes lifecycle, cloning, failed-update, input-validation,
and simple count/probability checks. The separate differential runner compares
learned statistics, predictions, all three probability methods, and weighted
scores against the pinned local sklearn build. It exercises weighted and
incremental fits, priors, absent classes, single-class fits, smoothing,
Bernoulli thresholds, complement normalization, and categorical growth.
See the [README](README.md) for reproducible commands.

Primary local references are `../scikit-learn/sklearn/naive_bayes.py`,
`../scikit-learn/sklearn/tests/test_naive_bayes.py`, and
`../scikit-learn/doc/modules/naive_bayes.rst`. Mathematical references are the
Gaussian weighted variance merge by Chan, Golub and LeVeque; the multinomial
and Bernoulli models in Manning, Raghavan and Schütze; and complement weights
in Rennie et al. (2003), all cited and described by the pinned source/guide.
Upstream attribution is retained in [LICENSES](../../LICENSES/naive-bayes-scikit-learn.txt).

## Extending this family

Shared ownership and NuMojo extension layouts are in
[plumbing.md](plumbing.md). The [dense scope](scope.md) summarizes supported and deferred capabilities. Public imports remain unchanged;
shared helpers live in `_naive_bayes_common`, and preserved implementations
are reached through the `naive_bayes` facade.

## Per-feature categorical minima

Use `CategoricalNB(min_categories_values=List[Int]([3, 4]))` to reserve at least
three categories for the first feature and four for the second. Observed category
indices can grow these limits. Smoothing includes reserved categories, so the
model can predict a category absent from training if its slot was allocated.

The separate `min_categories_values` keyword is the typed Mojo equivalent of
passing an integer vector to scikit-learn's `min_categories`. It accepts one
signed integer per feature or a singleton that broadcasts across all features.
Zero and negative vector entries use the observed size, as in scikit-learn.
The preserved scalar `min_categories` argument requires a positive integer.

Vectors take precedence when both forms are supplied. A named scalar update
clears the vector; a vector supplied in the same update takes precedence.
`set_params(min_categories_values=Optional[Optional[List[Int]]](Optional[List[Int]](None)))`
clears the vector and restores the stored scalar (or inference when it is None).
`get_params`, `set_params(params)`, clone, and fitted copy own independent vectors.
Construction accepts an owned List; pass `.copy()` to retain your own copy.
Validation happens during fit or partial_fit; failed updates preserve learned state.

Each partial_fit reports the current batch's inferred `n_categories_`, bounded
below by the configured minima. Previously allocated count buffers never shrink
during partial_fit. Ordinary fit starts fresh, so smaller minima can shrink them.
Native lifecycle tests cover these contracts; the differential fixtures compare
weighted counts, smoothing, predictions and incremental growth with the pinned
scikit-learn checkout using the existing 1e-7 absolute/relative likelihood tolerance.
Counts and category dimensions are also checked exactly in the native tests.

### CategoricalNB native model files

Use `CategoricalNBSchema[D, dtype]` from `moxie.naive_bayes_serialization` with
the [experimental native archive API](../serialization.md). Choose the same
built-in label domain and feature dtype used to instantiate the estimator.

```mojo
from moxie.naive_bayes_serialization import CategoricalNBSchema
from moxie.serialization import load_model, save_model

comptime Schema = CategoricalNBSchema[]
save_model[Schema](model, "categorical.moxie")
var restored = load_model[Schema]("categorical.moxie")
```

The schema supports fitted and unfitted models. It stores the scalar and
vector minimum settings, the latest fit warning, and the full learned tables
even when a later batch reports smaller `n_categories_` values. A fitted model
can predict and continue weighted `partial_fit` immediately after loading.
The categorical archive oracle can be run with
`tests/naive_bayes/check_sklearn.py --round-trip-categorical --batch-size 12`
using the pinned reference environment.


## Behavioral compatibility decisions

These classifications refer to sklearn revision `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
A retained deviation is not strict reference parity.

| Behavior | Classification | Regression evidence |
| --- | --- | --- |
| Negative sample weights | Reference-compatible signed fit, incremental fit and weighted accuracy | `tests/naive_bayes/check_sklearn.py` covers signed class counts, zero totals, scalar weights, learned statistics and probabilities. `tests/naive_bayes/test_serialization.mojo` covers signed archive round trips and continued training |
| All-zero-weight batches | Reference-compatible rejection for all five estimators; the pinned `_check_sample_weight` rejects them | Same differential rejection cases; `tests/naive_bayes/test_input_compat.mojo` covers scalar zero and rollback |
| Categorical fractional features | Reference-compatible truncation toward zero in fit, partial_fit and prediction, including values between -1 and 0 | Differential fractional List/Float32/Float64 cases and `test_categorical_arrays.mojo` |
| Signed and singleton `min_categories_values` | Reference-compatible elementwise maximum with observed sizes, with singleton broadcasting | Differential fit and incremental cases and native CategoricalNB archive round trip |
| Bernoulli vector alpha | Retained native deviation: smooth each feature with its own alpha; do not reproduce the pinned denominator broadcasting bug | Differential square/rectangular bug probes and independent scalar-sklearn fits, checked after each update |
| Negative finite discrete `class_prior` entries | Reference-compatible learned log priors and predictions, with no NumPy runtime warning in Mojo | `tests/naive_bayes/check_sklearn.py` and `tests/naive_bayes/test_serialization.mojo` |
| Unknown labels in discrete `partial_fit` | Reference-compatible on the first and subsequent calls. For one fitted class, these rows count toward that class. For two fitted classes and at most two distinct labels in the batch, they count toward the first sorted class. Otherwise they contribute no counts. CategoricalNB still uses their features to determine category dimensions. GaussianNB rejects unseen training labels. | `tests/naive_bayes/check_sklearn.py` and `tests/naive_bayes/test_reference_edges.mojo` |
| Gaussian Float32 input with default estimator | Retained native deviation: a fixed compile-time state/output dtype defaults to Float64 across calls; choose `GaussianNB[dtype=DType.float32]` for Float32 reference behavior | `tests/naive_bayes/gaussian/contracts.mojo` distinguishes the two variances on large-offset input; typed differential fixtures check both arithmetic dtypes; default-estimator Float32 fixtures use a Float64 sklearn oracle after preserving input rounding |

A first discrete batch whose rows all contribute zero counts still initializes
the model. Native archives preserve that fitted state and allow training to
resume after loading.

Run `pixi run build`, `pixi run test`, then
`builds/naive-bayes-reference-env/bin/python tests/naive_bayes/check_sklearn.py` and
`builds/naive-bayes-reference-env/bin/python tests/naive_bayes/gaussian/parity.py`.
See the setup instructions in the differential driver for installing the exact
local sklearn source as a tooling-only oracle.

The differential fixtures compare learned state after every incremental batch,
class order and exact predicted labels, and all three probability outputs.
NaNs must match NaNs; infinities must match sign; neither is accepted by a finite
tolerance. Float64 checks use `1e-7 * (1 + abs(expected))`, allowing accumulated
reduction/libm error; typed Gaussian Float32 checks use `3e-5` by the same rule
for same-dtype reductions. These are numerical tolerances, never label tolerances.
For default Gaussian estimators with Float32 storage, the family oracle widens
already-rounded input values to Float64, explicitly testing the retained native
arithmetic contract. It does not claim direct Float32 reference parity. Near
singular models can have visibly different probabilities, not just different
last bits; the Gaussian contracts pin a 0.5-versus-1.0 normalization example. The
separate typed Gaussian suite compares each selected arithmetic dtype directly.
Use `tests/naive_bayes/check_sklearn.py --start N --stop M` to reproduce the half-open case
range printed by a run without compiling unrelated cases.
Fixed seeds cover randomized row/feature counts, rare classes arriving late,
singleton and uneven partitions, large weight ratios, extreme feature scales,
and exact/near ties. This bounded campaign does not establish exhaustive parity.
