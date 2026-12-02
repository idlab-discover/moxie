# Dense classification metrics

Import dense classification metrics from `moxie.metrics`.

```mojo
from moxie.metrics import accuracy_score, hamming_loss, zero_one_loss

def main() raises:
    var y_true = List[String](["cat", "dog", "cat"])
    var y_pred = List[String](["cat", "cat", "cat"])
    print(accuracy_score(y_true, y_pred))                 # 2/3
    print(zero_one_loss(y_true, y_pred, normalize=False))  # 1.0
    print(hamming_loss(y_true, y_pred))                   # 1/3
```

The three agreement functions return `Float64`. Accuracy counts rows where
every label matches. Zero-one loss counts rows with any mismatch. Both return fractions by
default and accept `normalize=False` for counts. Hamming loss returns the
fraction of mismatched entries, so it can differ from zero-one loss on
multilabel targets.

The two targets use the same representation and dtype. Use `List[Int]`,
`List[String]`, `moxie.utils.multiclass.StringTarget`, or a NuMojo `NDArray` of
Boolean, Int32, Int64, Float32, or Float64. Numeric labels must be finite and
integral. A vector and a single-column matrix can be paired inside the same
representation. Numeric multilabel indicators must have matching widths and
pass the shared [label validation](../utils/multiclass.md).
NuMojo array inputs can be strided. Inputs are borrowed for the call.

`sample_weight` is an optional rank-one `NDArray[DType.float64]` containing
one finite value per sample. Pass an existing optional array directly, or
use `sample_weight=weights.view()` to wrap a shared view of a plain array.
Counts use the sum of the relevant weights and fractions divide by the total
weight. For multilabel Hamming loss the denominator is the total weight
times the number of columns.

Empty samples, unsupported shapes and kinds, invalid weights, and all-zero
weights raise Mojo `Error` with a `ValueError:` prefix. Signed weights are
accepted. Weights that cancel to zero raise `ZeroDivisionError:` when
normalizing accuracy, zero-one loss, or single-label Hamming loss. Multilabel
Hamming loss follows the reference's IEEE infinity or NaN result for zero
total weight. It does so without a Python runtime warning.

## Confusion matrix display

```mojo
from moxie.metrics import ConfusionMatrixDisplay

def main() raises:
    var truth: List[String] = ["cat", "dog", "dog"]
    var prediction: List[String] = ["cat", "cat", "dog"]
    var display = ConfusionMatrixDisplay.from_predictions(truth, prediction)
    display.figure_.value().savefig("confusion.svg")
```

`from_predictions` uses the sorted union of the true and predicted classes
unless you pass `labels`. Pass `display_labels` to rename the ticks without
changing which classes contribute. `from_estimator(classifier, X, y)` calls
the fitted classifier's typed `predict` once. The target and prediction
representations must match. Both factories support `List[Int]`,
`List[String]`, single-column `StringTarget`, and Boolean, Int32, Int64, Float32,
and Float64 label arrays. They inherit the dense confusion matrix's target
validation, including rejection of empty targets and all-zero weights.

The factories return exact Int64 counts by default. Choose
`ConfusionMatrixDisplay[DType.float64]` for Float64 sample weights or
`normalize="true"`, `"pred"`, or `"all"`. Direct construction takes a
nonempty square matrix, infers its dtype, and copies it, including strided
views. It numbers unnamed classes from zero. Call `plot()` after direct
construction or to refresh the diagram after editing its data.

The factories render immediately. `plot()` updates `figure_` in place.
All three entry points accept `include_values`, `colorbar`, and
`xticks_rotation="horizontal"` or `"vertical"`. The native heatmap uses
one blue palette and formats numbers with Mojo's scalar display.
`figure_` contains an owned SVG snapshot with `to_svg()` and `savefig(path)`.
Matplotlib axes, colormap objects, format strings, and artist styling
arguments have no native counterpart in this API.

## Hinge loss

`hinge_loss(y_true, pred_decision, labels=None, sample_weight=None)` returns
the mean hinge loss as a `Float64`. Pass Float32, Float64, or Int64 decisions
in a NuMojo array. With two observed classes, use a vector or a one-column
matrix with positive decisions for the greater class. A single observed
class uses the reference's negative encoding. Multiclass decisions have one
column per class in sorted order. The margin subtracts the strongest competing
decision from the decision for the true class.

Pass a typed `List` as `labels` when a multiclass split omits classes. The
column order follows the sorted distinct labels. Binary sign depends on the
observed classes. An explicit list with at most two labels and more than two
observed classes raises an error. Targets accept the single-label
representations described above. Numeric targets use the shared finite
integer label contract. Decisions and weights must be finite. Inputs may have
strided layouts. All-zero weights raise `ValueError:` under the shared
weight contract. Signed weights that cancel raise `ZeroDivisionError:`.
Multiclass margins use the decision dtype, and the mean
accumulates in Float64, so unweighted Float32 results can differ from NumPy
in the final rounding step.

For cross-validation, use [a custom scorer](#custom-scorers-and-scoring-checks)
with a response callback that calls `decision_function`. Pass the scorer's
metadata through as `sample_weight` and set `greater_is_better=False` to
rank lower losses higher.

## Cohen's kappa

`cohen_kappa_score(y1, y2, labels=None, weights=None, sample_weight=None,
replace_undefined_by=NaN)` returns chance-adjusted agreement as a `Float64`.
Use the matching single-label representations and Float64 weight vector
described above. Pass a typed `List` to select labels explicitly. At least one
selected label must occur in `y1`. Only samples with both labels in the
selection contribute to the score.

By default every disagreement has the same penalty. Set `weights="linear"`
or `weights="quadratic"` to penalize disagreements by the distance or squared
distance between class positions. Positions follow the supplied label order
or the sorted union of both targets. Zero retained weight or zero expected
disagreement emits an `UndefinedMetricWarning:` on stderr and returns
`replace_undefined_by`, which accepts NaN or a value in `[-1, 1]`.

To score held-out classifier predictions, pass a callback like this one to
`make_scorer[Estimator]`, with `Labels` matching the estimator's targets.

```mojo
def weighted_kappa(
    y: Labels, predicted: Labels, weights: Optional[NDArray[DType.float64]]
) raises -> Float64:
    return cohen_kappa_score(y, predicted, weights="quadratic", sample_weight=weights)
```

Kappa reuses the confusion module's label encoding, sample-weight validation
and observed-cell counts. The expected disagreement traverses the class
marginals in quadratic time with linear marginal storage. Numax
`linalg.blas.outer` and `linalg.array.blas.outer` require static dimensions
and output entire matrices. The Float64 reduction avoids allocating an
outer product and a penalty matrix.

## Confusion matrices and balanced accuracy

`confusion_matrix` puts true labels on rows and predicted labels on columns.
It uses the sorted union of both targets by default. An explicit `labels`
list sets the axis order and can include unobserved classes. Its elements
use the same type as the target labels. At least one label must occur in
`y_true`. Samples with either label outside the list are skipped. If a label
is repeated in the list, its last position receives the counts.

```mojo
from moxie.metrics import balanced_accuracy_score, confusion_matrix

def main() raises:
    var truth: List[String] = ["cat", "dog", "cat"]
    var predicted: List[String] = ["cat", "cat", "cat"]
    var labels: List[String] = ["dog", "cat"]
    var counts = confusion_matrix(truth, predicted, labels=labels.copy())  # [[0, 1], [0, 2]]
    var recalls = confusion_matrix(truth, predicted, labels=labels^, normalize="true")
    print(counts, recalls, balanced_accuracy_score(truth, predicted))  # score is 0.5
```

Omit both `sample_weight` and `normalize` for `NDArray[DType.int64]`
counts. Supplying either keyword selects `NDArray[DType.float64]`, including when
the weight is an empty optional. Pass `normalize="true"`
for row normalization, `"pred"` for columns or `"all"` for the grand total.
Zero divided by zero yields a zero entry. Infinite results saturate to the
largest finite value with the same sign.

`balanced_accuracy_score` averages per-class recall and uses
`adjusted=True` to subtract the chance baseline and rescale. It skips NaN
recalls, including classes present only in predictions. It returns a
`Float64` and uses the same optional weights as `confusion_matrix`. Both
functions accept binary and multiclass targets. They raise for empty inputs
and for multilabel or other multioutput targets. They follow the reference's
numeric behavior for one-class results and suppressed NaN recalls without
emitting Python warnings.

## Multilabel confusion matrices

`multilabel_confusion_matrix` returns an array of shape `(n_matrices, 2, 2)`.
Each matrix has true negatives and false positives in its first row and false
negatives and true positives in its second. Binary and multiclass targets
produce one-vs-rest matrices for the sorted union of true and predicted labels.
Dense multilabel targets produce one matrix per indicator column. Set
`samplewise=True` on a multilabel target for one matrix per sample.

Use a typed `labels` list to select or reorder the matrices. On a multilabel
target the entries are integral column indices in the target's dtype. On a
single-label target an absent class has only true negatives. Repeated entries
are retained. In samplewise mode the selected columns, including repeated
ones, determine each sample's counts.

Omitting `sample_weight` always returns `NDArray[DType.int64]`, including on
single-label inputs with no matching predictions where scikit-learn returns
Float64. Supplying the keyword selects `NDArray[DType.float64]`, including
when the optional weight is empty. Weights are a Float64 vector with one
value per sample. In samplewise mode each matrix is scaled by its sample's
weight. Strided numeric inputs and weights are read in logical order.

A scorer must return a scalar. For example, a prediction-based callback can
derive a false-positive rate from the matrix for class 1 and pass it to
`make_scorer` with `greater_is_better=False`. Forward the callback's
`sample_weight` to use the held-out weights during cross-validation.
[Weighted scorer example](../../tests/metrics/scorer_factory.mojo)

## Matthews correlation coefficient

`matthews_corrcoef` measures agreement between binary or multiclass labels
and returns `Float64`. It accepts the same single-label targets and optional
weights as `balanced_accuracy_score`, including strided arrays, single-column
arrays, and signed weights. It uses the weighted confusion counts and their
marginals, keeping only observed class pairs in memory. A zero covariance
denominator gives 0. If both targets contain the same single label, the metric
also emits a `UserWarning` message on stderr. With signed weights, a negative
variance product yields IEEE NaN without a runtime warning.

Validation in `tests/metrics/matthews_parity.py` compares against the pinned
scikit-learn revision at an absolute tolerance of `1e-14`. Sequential Float64
accumulation can round differently from NumPy's reductions. The native check
also exercises 16,384 distinct classes.

## Precision, recall and F-scores

`precision_recall_fscore_support` returns a `ClassificationScores` record by
default. Its `precision`, `recall`, `fscore`, and `support` fields are
`List[Float64]` values, with one element per selected label. The default
order is the sorted union of labels in both targets. An explicit typed
`labels` list preserves order and repetitions and may include unobserved
single labels. For multilabel targets, `labels` selects zero-based columns.

Pass an `average` string to get an `AveragedClassificationScores` record with
three `Float64` fields. The individual functions `precision_score`,
`recall_score`, `f1_score`, and `fbeta_score` return one `Float64` and default
to binary averaging. Retrieve individual per-label lists from the
`ClassificationScores` record.

| Average | Calculation |
| --- | --- |
| `"binary"` | Score the positive label. Numeric targets default to label 1. For two string classes, supply the positive string as `pos_label`. |
| `"micro"` | Pool the counts for selected labels before dividing. |
| `"macro"` | Give each selected label equal weight. |
| `"weighted"` | Weight each selected label by its support. |
| `"samples"` | Score each multilabel sample independently, then average by sample weight. |

`labels` applies outside binary averaging. `pos_label` applies only to
binary averaging. `fbeta_score` takes a required `beta`. A beta of zero gives
precision and positive infinity gives recall. `precision_recall_fscore_support`
uses beta 1 by default.

`zero_division` is an optional `Float64`. Omit it to return zero for an
undefined score and emit an `UndefinedMetricWarning` message on stderr.
Supply 0, 1, or NaN explicitly for silent behavior. NaN values are excluded
independently for each metric when averaging. An average with zero total
weight falls back to the corresponding unweighted mean of defined scores.
The native API selects its return type by the presence of the `average`
keyword on `precision_recall_fscore_support`. The per-label overload has a
fixed default and emits warnings only for undefined scores.

```mojo
from moxie.metrics import f1_score, precision_recall_fscore_support

def main() raises:
    var truth: List[String] = ["cat", "dog", "cat"]
    var predicted: List[String] = ["cat", "cat", "cat"]
    var scores = precision_recall_fscore_support(truth, predicted, zero_division=0.0)
    print(scores.fscore, scores.support)  # [0.8, 0.0], [2.0, 1.0]
    print(f1_score(truth, predicted, average="macro"))  # 0.4
```

## Jaccard similarity

`jaccard_score` divides the weighted intersection by the weighted union. It
accepts the same dense targets, label selection, and five averages as
precision and recall. Multiclass targets require a nonbinary average. Use
`jaccard_score_raw` for scikit-learn's `average=None` behavior. It returns a
`List[Float64]` in the supplied label order, or sorted label order by default.

Omit `zero_division` to return zero for an empty union and emit an
`UndefinedMetricWarning` on stderr. Pass `0.0` or `1.0` for a silent
fallback. A nondefault `pos_label` used outside binary averaging emits a
`UserWarning` on stderr. If every selected support is zero, weighted
averaging uses the unweighted mean. If nonzero weights cancel in a weighted
or samples average, the metric raises `ZeroDivisionError:`.

## Classification reports

`classification_report` returns a text table with precision, recall, F1,
and support for each class. `digits` defaults to 2 and controls the printed
precision of the scores. Use `classification_report_dict` for unrounded
values. It returns a `ClassificationReport` whose `rows` map names to
`ClassificationReportRow` records with `precision`, `recall`, `f1_score`, and
`support` fields. Its scalar `accuracy` is an `Optional[Float64]`. Separate
entry points give text and dictionary callers concrete return types.

```mojo
from moxie.metrics import classification_report, classification_report_dict

def main() raises:
    var truth: List[String] = ["cat", "dog", "cat"]
    var predicted: List[String] = ["cat", "cat", "dog"]
    print(classification_report(truth, predicted), end="")
    var report = classification_report_dict(truth, predicted)
    print(report.rows["cat"].f1_score, report.accuracy.value())
```

Reports accept the target representations, sample weights, and
`zero_division` described above. Label order defaults to the sorted union of
the targets, or column order for multilabel indicators. Explicit `labels`
can select, reorder, or repeat classes. Unobserved single labels have zero
support. `target_names` supplies display names in selected label order.
If names and explicitly supplied labels have different lengths, the report
prints a warning on stderr and renders the paired rows. The averages still
use all selected labels. With inferred labels, a length mismatch raises.

Macro and weighted averages appear in every report. Single-label reports
display accuracy when the selection covers every observed label and the
micro average when it covers a subset. Multilabel reports include both
micro and samples averages. Repeated display names occupy separate text
rows. In the dictionary the last row with a given name wins, and the name
`accuracy` maps to its scalar precision, mirroring scikit-learn's reserved
key. An empty label selection can produce a dictionary of averages. Text
output requires at least one available display name.

The native text path uses the shared fixed-decimal formatter for scores and
Mojo's numeric spelling for label names and weighted support. Inferred
numeric labels canonicalize signed zero. Explicit floating-point label
names retain the sign of zero.

## Class likelihood ratios

`class_likelihood_ratios(y_true, y_pred)` returns a
`Tuple[Float64, Float64]` in positive, negative order. It uses the same
single-label representations and class order as `confusion_matrix`. The
observed union can contain at most two classes. The effective class order
must have exactly two entries. Pass a typed list such as
`labels=List[Int]([0, 1])` to choose the negative and positive classes or
provide an unobserved class. The metric uses the same Float64 sample weight
validation as `confusion_matrix`.

An undefined ratio defaults to NaN. Pass a typed `replace_undefined_by`
tuple in positive, negative order to replace the affected ratio. For
example, `replace_undefined_by=(Float64(1), Float64(1))` selects the reference
fallback of one for either ratio. The positive replacement must be at least
one and the negative replacement must be in `[0, 1]`. Either can be NaN.
Undefined cases emit concise `UndefinedMetricWarning` messages on stderr.
With zero positive-class support, a ratio may still produce IEEE NaN or
infinity through division, following the pinned reference. Mojo emits no
additional runtime arithmetic warning.

## Model selection

A `TypedScorer` can use metrics directly on the estimator's predictions.
With `Metadata = Optional[NDArray[DType.float64]]`, its score method can use
the fold-local weights selected by its `CVAdapter`.

```mojo
return f1_score(y, estimator.predict(X), sample_weight=metadata)
```

See the [GaussianNB scorer example](../../tests/metrics/scorer.mojo) for the
full adapter and its use with `cross_val_score` for accuracy, balanced
accuracy, and binary F1.

### Named classification scorers

`get_scorer[Estimator]("f1_weighted")` returns a
`ClassificationScorer[Estimator]` bound to the estimator's `predict` method.
Use the same concrete type for the adapter's `Scorer` and for lists of named
scorers passed to `cross_validate`. The estimator type determines the input and
target types. The default `ClassificationScorer[Estimator]()` evaluates
accuracy. If the adapter supplies Float32 score weights, use
`get_scorer[Estimator, DType.float32]` and the corresponding scorer type.

```mojo
from moxie.linear_model import LogisticRegression
from moxie.metrics import ClassificationScorer, get_scorer
from moxie.model_selection import DenseSupervisedAdapter
from numojo import NDArray

comptime E = LogisticRegression[]
comptime Scorer = ClassificationScorer[E]
comptime Adapter = DenseSupervisedAdapter[E, NDArray[DType.int64], S=Scorer]

def main() raises:
    var scorer = get_scorer[E]("f1_weighted")
    var adapter = Adapter(scoring=scorer^)
```

`get_scorer_names()` lists the registered names in alphabetical order.
The label scorers cover `accuracy`, `balanced_accuracy`, `matthews_corrcoef`, and the
binary, macro, micro, samples, and weighted forms of `f1`, `jaccard`,
`precision`, and `recall`. The unqualified forms of those four metrics use
binary averaging with the numeric positive label 1.
The `_samples` names require multilabel indicator arrays. For string labels,
use a nonbinary average or supply a custom typed scorer that passes `pos_label`
to the metric. Unknown names raise `ValueError:` at lookup.

`positive_likelihood_ratio` and `neg_negative_likelihood_ratio` call
`predict` and select the positive ratio or the negated negative ratio.
Both select the fallback of one before applying the sign. The named scorers
reject supplied sample weights, matching the pinned scikit-learn scorer
wrappers. For weighted scoring, pass weights to `class_likelihood_ratios`
through a custom typed scorer.

The registry also includes [negative log loss and D² log loss](log_loss.md#named-probability-scorers),
[Brier scorers](brier.md#named-scorers), and [ranking scorers](ranking.md#named-ranking-scorers).
These names can appear in the same scoring list or alias mapping as label metrics.

Named prediction, probability, and decision scorers for classification accept
`NDArray[DType.bool]` vectors and single-column arrays. Binary scoring uses
`True` as the positive class. Scorers that accept multilabel targets also accept
Boolean indicator arrays. Use `List[Scalar[DType.bool]]` for Boolean lists.
The scorer materializes these lists as Boolean vectors before computing the metric.
Scorers that accept weights receive optional fold-local weights through
`score_metadata`. Supply fit weights independently through `fit_metadata`.

### Custom scorers and scoring checks

`make_scorer[Estimator](score_func)` returns a copyable
`MetricScorer` that calls the estimator's `predict` method. The metric
is a thin Mojo function taking `(y_true, response, metadata)` and returning
`Float64`. Pass metric options in that function and use `metadata` for
fold-local weights. Set `greater_is_better=False` to negate a loss.

```mojo
from moxie.linear_model import LogisticRegression
from moxie.metrics import check_scoring, fbeta_score, make_scorer
from numojo import NDArray

comptime E = LogisticRegression[]
comptime Labels = NDArray[DType.int64]
comptime Weights = Optional[NDArray[DType.float64]]

def f2(y: Labels, predicted: Labels, weights: Weights) raises -> Float64:
    return fbeta_score(y, predicted, beta=2, sample_weight=weights)

def main() raises:
    var estimator = E()
    var scorer = check_scoring(estimator, scoring=make_scorer[E](f2))
```

For probabilities or decision scores, pass a thin `response_method` function
that accepts `(estimator, X)` and returns the representation the metric needs.
The response function selects the estimator method and any class column;
its return type can differ from the target type. Errors from either callback
propagate as Mojo errors.

`check_scoring(estimator, scoring="balanced_accuracy")` resolves a registry
name. Passing a typed scorer checks its estimator type at compile time and
returns that scorer. Omitting `scoring` or passing `None` delegates to the
estimator's `score` and requires the `SupervisedScorer` capability.

For multiple metrics, pass a `List[String]` of distinct registry names, a
`Dict[String, String]` mapping metric names to registry names, or a
`Dict[String, S]` mapping metric names to one concrete copyable scorer type
`S`. All three forms require a nonempty collection and nonempty metric names.
The returned `MultiMetricScorer[S]` owns its configuration and preserves list
order or dictionary iteration order. Its `score(estimator, X, y, metadata)`
returns a `Dict[String, Float64]`. Each scorer receives the same typed
metadata, calls its own estimator response, and propagates errors.

Use the group's `scorers()` and `metric_names()` with `cross_validate` or
the dense search constructors. These methods return owned copies in matching
order. Model selection fits once per fold and uses its own `ErrorPolicy` for
per-metric errors.

```mojo
from moxie.linear_model import LogisticRegression
from moxie.metrics import ClassificationScorer, check_scoring
from moxie.model_selection import DenseSupervisedAdapter, cross_validate
from numojo import NDArray

comptime E = LogisticRegression[]
comptime Labels = NDArray[DType.int64]
comptime Adapter = DenseSupervisedAdapter[E, Labels, S=ClassificationScorer[E]]

def evaluate(X: NDArray[DType.float64], y: Labels) raises:
    var estimator = E()
    var scoring = check_scoring(estimator, scoring=["f1_macro", "neg_log_loss"])
    var result = cross_validate[Adapter](
        estimator, X, y, Adapter(),
        scorers=scoring.scorers(), metric_names=scoring.metric_names(),
    )
```

## Validation

From the repository root, use the locked Mojo 1.0.0 / MAX 26.5.0 environment,
the live dependency checkouts in `DEPENDENCIES.json`, and a Python
environment built from the pinned local scikit-learn revision. Set
`SKLEARN_PYTHON` to that environment's Python executable.

```sh
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mkdir -p builds/metrics
mojo build -I builds/deps tests/metrics/classification.mojo -o builds/metrics/classification
mojo build -I builds/deps tests/metrics/scorer.mojo -o builds/metrics/scorer
mojo build -I builds/deps tests/metrics/precision_recall.mojo -o builds/metrics/precision_recall
mojo build -I builds/deps tests/metrics/classification_report.mojo -o builds/metrics/classification_report
"$SKLEARN_PYTHON" tests/metrics/parity.py builds/metrics/classification builds/metrics/scorer builds/metrics/precision_recall builds/metrics/classification_report
```

The comparison runs the four native contract binaries, checks the installed
oracle sources against the committed reference bytes, and compares results
with a Float64 absolute tolerance of `1e-14` for the tested inputs. The
tolerance allows for different reduction order. Report tests also compare
complete text output and warning categories and messages.

```sh
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/metrics/likelihood_ratios.mojo -o builds/metrics/likelihood_ratios
"$SKLEARN_PYTHON" tests/metrics/likelihood_ratios_parity.py builds/metrics/likelihood_ratios
```

The likelihood-ratio probe compares both ratios, invalid inputs and warning
categories. Its weighted cases cover signed and strided weights. It uses the
same confusion accumulation as `confusion_matrix`, with a two-by-two result.

```sh
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/metrics/cohen_kappa.mojo -o builds/metrics/cohen_kappa
"$SKLEARN_PYTHON" tests/metrics/cohen_kappa_parity.py builds/metrics/cohen_kappa
```

The kappa probe checks label order, nominal and ordinal penalties, signed and
strided weights, undefined cases, and input validation. It uses a Float64
absolute tolerance of `1e-14` for reduction-order differences and compares
warning categories. The scorer factory probe also checks direct scoring and
three cross-validation folds with held-out weights.

```sh
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/metrics/multilabel_confusion.mojo -o builds/metrics/multilabel_confusion
"$SKLEARN_PYTHON" tests/metrics/multilabel_confusion_parity.py builds/metrics/multilabel_confusion
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/metrics/scorer_factory.mojo -o builds/metrics/scorer_factory
"$SKLEARN_PYTHON" tests/metrics/scorer_factory_parity.py builds/metrics/scorer_factory
```

The multilabel confusion probe checks class-wise and sample-wise shape,
selection order, strided inputs, signed sample weights, and rejection cases.
It uses a Float64 absolute tolerance of `1e-14` for reduction-order
differences. The scorer probe checks a direct weighted false-positive-rate
score and three folds with held-out weights. The implementation reuses the
precision and recall tallies. Numax `bincount` needs encoded classes and
separate inputs for the joint and marginal counts. Its `count_nonzero`
reduces an entire tensor. The existing tallies avoid materializing a
class-square table or an indicator-sized temporary for the count reduction.

The implementation reuses `moxie.utils.multiclass.type_of_target` for numeric target
validation. Numax `not_equal` produces a separate mask on its row-major
tensor interface. Numax `count_nonzero` produces one global count through a
host copy. The native reduction reads the existing strided NuMojo arrays
and accumulates row matches and mismatches without an intermediate mask or
weighted array. Shared target-kind validation still uses its label workspace.

The confusion matrix uses label codes and scatters counts directly into the
NuMojo output. Numax `bincount` uses a row-major tensor, stages inputs through
`to_host()`, and returns a separate tensor. Using it would also require
materializing flattened pair indices and weights. Balanced accuracy aggregates
observed pairs in Mojo dictionaries and reduces them in class order without
allocating a square matrix. Sequential Float64 reductions can round differently
from NumPy's pairwise reductions when weights differ greatly in magnitude.

Precision, recall, and F-scores reuse numeric-label and weight validation
from the classification metrics. One pass over single-label targets counts
true and predicted occurrences and true positives in a label-keyed table.
Numax `bincount` would require separate encoded arrays and a true-positive
subset. For multilabel targets the corresponding counts are fused over
logical NuMojo indices. The existing Numax `count_nonzero` folds the entire
tensor; combining elementwise masks and reductions would require
indicator-sized temporaries for the weighted row or column counts.

Reports reuse those counts for the per-label, micro, macro, and weighted
scores. Multilabel reports also reuse the existing samplewise reduction.
Report formatting uses the same fixed-decimal operation as the tree exporter.

Jaccard reuses the same counts and reduces in Float64. Its focused oracle
checks label order, signed and strided weights, empty unions, the warning
categories, and invalid inputs within the same `1e-14` absolute tolerance.

```sh
mojo build -I builds/deps tests/metrics/jaccard.mojo -o builds/metrics/jaccard
"$SKLEARN_PYTHON" tests/metrics/jaccard_parity.py builds/metrics/jaccard
```

To verify the public registry and the existing model-selection aliases:

```sh
validation_tests=families/model_selection/algorithms/validation/tests
mojo build -I builds/deps -I "$validation_tests" tests/metrics/scorer_registry.mojo -o builds/metrics/scorer_registry
mojo build -I builds/deps "$validation_tests/named_classification_scoring.mojo" -o builds/metrics/named_classification_scoring
"$SKLEARN_PYTHON" tests/metrics/scorer_registry_parity.py builds/metrics/scorer_registry builds/metrics/named_classification_scoring
```

The registry suite checks the supported name order, weighted binary scores,
multilabel samples averages, lookup and scoring errors, and named metrics in
weighted binary and multiclass logistic-regression CV. It covers Float32
string-label and Float64 numeric probability scoring, decision-response
precedence, probability fallback, average precision with either binary class
order and missing positives, and top-k tie behavior. It checks the existing
type aliases across eleven target representations with strided Float32 score
weights. Boolean tests cover reversed targets, single-column predictions,
weighted multilabel scores, and the class order used for likelihood ratios.

The same registry checks all nine [named partition scorers](clustering.md#named-partition-scorers)
with numeric and string labels, invalid inputs, and unweighted held-out scores
through both single-name and list-of-names cross-validation.

The scorer factory contract covers custom label metrics, explicit probability
responses, weighted cross-validation, loss signs, and default, named, and
custom scoring checks. Label-based scores use an absolute tolerance of
`1e-14`. Probability scores from independently fitted logistic models use
`1e-9` to account for solver rounding.

```sh
mojo build -I builds/deps tests/metrics/scorer_factory.mojo -o builds/metrics/scorer_factory
"$SKLEARN_PYTHON" tests/metrics/scorer_factory_parity.py builds/metrics/scorer_factory
```

The multimetric contract checks ordered registry names, aliases, custom typed
scorers, invalid collections, and scoring errors. The pinned comparison checks
four direct scores and six weighted CV scores at an absolute tolerance of
`1e-14`.

```sh
mojo build -I builds/deps tests/metrics/multimetric_scoring.mojo -o builds/metrics/multimetric_scoring
"$SKLEARN_PYTHON" tests/metrics/multimetric_scoring_parity.py builds/metrics/multimetric_scoring
```

## Int32 labels with named scorers

Pass `NDArray[DType.int32]` to dense classification metrics that accept
numeric label arrays. Values, including adjacent classes above the Float32
exact-integer range, retain their Int32 identity. For an estimator such as
`SVC[Int32]`, named classification scorers also accept its `List[Int32]`
target and prediction. They materialize those lists as Int32 vectors for
the metrics. The dense model selection adapter preserves the estimator's
list or array representation while selecting folds and collecting predictions.

Run the focused checks from the repository root with the locked Mojo toolchain
on `PATH` and the pinned scikit-learn Python environment for the comparator.

```bash
mkdir -p builds/metrics/int32-classification
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/metrics/int32_classification.mojo -o builds/metrics/int32-classification/int32_classification
python tests/metrics/int32_classification_parity.py builds/metrics/int32-classification/int32_classification
```

The check compares strided labels, confusion counts, weighted multilabel metrics,
and stratified cross-validation with SVC and logistic regression. It also
asserts label output types and invalid-input errors in Mojo. The comparator
allows absolute error of `1e-7` for logistic regression probability scores
because the independently fitted LBFGS solvers can terminate at different
iterates. Direct metric values and other fold scores use `1e-14` for Float64
rounding. Counts and predicted labels must match exactly.
