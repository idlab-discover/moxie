# Dense ranking metrics

The following functions are available from `moxie.metrics`.

| Function | Result and options |
| --- | --- |
| `confusion_matrix_at_thresholds(y_true, y_score)` | `ThresholdConfusionMatrix` with `tns`, `fps`, `fns`, `tps` and descending `thresholds`. |
| `metric_at_thresholds(y_true, y_score, metric_func)` | `ThresholdMetric` with one typed callback result per descending threshold. |
| `roc_curve(y_true, y_score)` | `RocCurve` with `fpr`, `tpr` and descending `thresholds`. The first threshold is positive infinity. `drop_intermediate=True` removes redundant points. |
| `precision_recall_curve(y_true, y_score)` | `PrecisionRecallCurve` with `precision`, `recall` and ascending `thresholds`. The final precision and recall are 1 and 0, with no corresponding threshold. Set `drop_intermediate=True` to prune redundant points. |
| `det_curve(y_true, y_score)` | `DetCurve` with `fpr`, `fnr` and ascending `thresholds`. The highest threshold can be positive infinity. Set `drop_intermediate=True` to prune points inside runs of constant true-positive counts. |
| `roc_auc_score(y_true, y_score)` | Float64 area under the ROC curve. For binary targets, the greater label is positive and `max_fpr` in (0, 1] gives standardized partial area. For multiclass targets, specify `multi_class="ovr"` or `"ovo"`. |
| `roc_auc_score_raw(y_true, y_score)` | Float64 vector containing ROC AUC per multilabel column or per multiclass one-vs-rest probability column. This is the typed equivalent of scikit-learn's `average=None`. |
| `average_precision_score(y_true, y_score)` | Float64 binary, multiclass or multilabel precision using recall increments as weights. The default positive label is 1. |
| `average_precision_score_raw(y_true, y_score)` | Float64 vector containing average precision per multiclass or multilabel score column, corresponding to `average=None`. |
| `top_k_accuracy_score(y_true, y_score)` | Float64 fraction of samples whose true class is among the `k` highest-scored classes. The default is `k=2`. Set `normalize=False` for the weighted count. |
| `auc(x, y)` | Float64 trapezoidal area. The x coordinates must be monotonic in either direction and contain at least two points. |
| `coverage_error(y_true, y_score)` | Mean maximal rank needed to cover all relevant labels in a sample. |
| `label_ranking_average_precision_score(y_true, y_score)` | Mean precision at the maximal tied rank of each relevant label. |
| `label_ranking_loss(y_true, y_score)` | Mean fraction of relevant–irrelevant label pairs tied or ordered with the irrelevant label first. |
| `dcg_score(y_true, y_score)` | Mean logarithmically discounted relevance at the ranks induced by the scores. The default logarithm base is 2. |
| `ndcg_score(y_true, y_score)` | Mean DCG normalized per row by the ideal DCG at the same cutoff. An all-zero relevance row contributes zero. |

The curve functions infer positive label 1 from `{0, 1}` or `{-1, 1}`
and their nonempty subsets. Pass `pos_label` explicitly for other domains,
including string domains and one-vs-rest ROC or precision-recall curves from
multiclass labels. Binary average precision supports `pos_label`. DET requires
exactly two observed classes.

Targets use an Int32, Int64, Float32 or Float64 NuMojo vector or one-column matrix,
`List[Int]`, `List[String]`, or a one-column `StringTarget`. Floating
labels must represent integers in the Int64 range. Binary scores use a finite
Float32 or Float64 NuMojo vector or one-column matrix. The coordinates for
`auc` accept those same float dtypes and shapes. Curves return named Float64
arrays, and arithmetic widens to Float64, including for Float32 inputs.
Warnings for absent classes go to stderr. Undefined ROC axes and ROC AUC
for a one-class target return NaN. If DET weights yield a zero class total,
the rate uses IEEE division without a NumPy runtime warning.

Sample-weighted metrics accept an optional Float64 weight vector.
Zero-weight rows do not contribute thresholds or counts. Nonfinite weights
raise errors in threshold-based metrics. For weighted multiclass one-vs-rest
ROC AUC, total support within `1e-8` of zero returns zero. Threshold
construction requires at least one nonzero sample weight. Tied scores are grouped
before calculating rates, and the sort preserves input order within ties.
Inputs are read through their NuMojo strides.

## ROC curve display

`RocCurveDisplay` renders a binary ROC curve to SVG. The prediction factory
uses the same thresholds and trapezoidal area as `roc_curve` and `auc`.
It accepts optional Float64 sample weights and `drop_intermediate`.
Pass a typed `pos_label` for string labels or numeric labels outside the
usual binary domains.

```mojo
from moxie.metrics import RocCurveDisplay

var display = RocCurveDisplay.from_predictions(y_test, y_score, plot_chance_level=True)
display.figure_.value().savefig("roc.svg")
```

`from_estimator(estimator, X, y)` reads the fitted class order through
`ClassifierClasses` and uses the second class by default. `response_method="auto"`
prefers an available `predict_proba`, then uses `decision_function`.
Selecting the first class takes the first probability column or negates
the binary decision scores. Responses use Float32 or Float64 NuMojo arrays.
The default legend name comes from the estimator's Mojo type.

For precomputed rates, construct `RocCurveDisplay(fpr=..., tpr=..., roc_auc=...)`
with Float64 arrays and optional area, name, and display label. Each display
owns one pair of rate arrays. The public `pos_label` is the printable label
shown on both axes. Call `plot` to replace the optional `figure_` snapshot.
It takes `name`, `plot_chance_level`, and `despine`. The figure exposes
`to_svg()` and `savefig("path.svg")`. A missing class retains the ranking
metric's NaN rates and warning, and nonfinite coordinates are omitted from
the SVG path.

After [assembling dependencies](#validation), build the display probe with the
locked toolchain. Run parity in the pinned scikit-learn environment with
Matplotlib installed. SVG coordinates and AUC agree within `1e-12` absolute
on the fixtures to account for floating-point arithmetic and SVG conversion.

```bash
mkdir -p builds/metrics/roc-curve-display
mojo build -O1 --fp-mode=contract=off -I builds/deps \
    tests/metrics/roc_curve_display.mojo -o builds/metrics/roc-curve-display/display
python tests/metrics/roc_curve_display_parity.py \
    builds/metrics/roc-curve-display/display builds/metrics/roc-curve-display/svg
```

## Precision-recall display

`PrecisionRecallDisplay` renders one binary precision-recall curve as an SVG
step plot. Its factories compute Float64 precision, recall, and average
precision using the ranking metrics. Optional Float64 sample weights affect
the curve and AP. The horizontal chance line uses the fraction of original
targets equal to the positive label, including rows with zero weight.

```mojo
from moxie.metrics import PrecisionRecallDisplay

var display = PrecisionRecallDisplay.from_predictions(
    y_test, y_score, plot_chance_level=True,
)
display.figure_.value().savefig("precision-recall.svg")
```

The prediction factory accepts the same binary target representations as
`RocCurveDisplay`. Supply a typed `pos_label` for string labels and numeric
domains outside the usual binary conventions. The estimator factory accepts
an estimator with `ClassifierClasses` and one of `ProbabilityPredictor` or
`DecisionFunction`. It defaults to the second fitted class. Its
`response_method="auto"` prefers available probabilities and falls back to
decision scores. Selecting the first class takes the first probability column
or negates decision margins. Both factories default to
`drop_intermediate=False`. Set it to `True` to prune the rendered curve while
preserving AP.

For precomputed results, construct
`PrecisionRecallDisplay(precision=..., recall=...)` with Float64 vectors or
one-column matrices of equal length. The display takes copies of those
arrays. Optional metadata includes `average_precision`, `name`, a printable
`pos_label` and `prevalence_pos_label` in [0, 1]. Call
`plot(name=..., plot_chance_level=..., despine=...)` to set or replace
`figure_`. The native figure provides `to_svg()` and `savefig("path.svg")`.
The SVG uses fixed axes and native styling. Multi-curve and cross-validation
display factories remain open.

After [assembling dependencies](#validation), build the probe with the locked
toolchain. Run the comparison with pinned scikit-learn and Matplotlib
installed. It compares step coordinates, AP, and the chance line. The
tolerance is `1e-12` for Float64 arithmetic and SVG conversion and `5e-8`
for unweighted Float32 scores where the reference uses Float32 divisions.

```bash
mkdir -p builds/metrics/precision-recall-display
mojo build -O1 --fp-mode=contract=off -I builds/deps \
    tests/metrics/precision_recall_display.mojo -o builds/metrics/precision-recall-display/display
python tests/metrics/precision_recall_display_parity.py \
    builds/metrics/precision-recall-display/display builds/metrics/precision-recall-display/svg
```

## DET curve display

`DetCurveDisplay` renders one binary detection error tradeoff curve as a
native SVG. The horizontal axis shows false positive rate and the vertical
axis shows false negative rate. Both axes use the standard normal quantile
scale with percentage ticks.

```mojo
from moxie.metrics import DetCurveDisplay

var display = DetCurveDisplay.from_predictions(y_test, y_score)
display.figure_.value().savefig("det.svg")
```

The factories accept the same target representations and optional Float64
sample weights as `det_curve`. They require two observed classes and prune
intermediate thresholds by default. Set `drop_intermediate=False` to keep
them. Use `pos_label` for string labels and numeric domains outside the
usual binary conventions. `from_estimator(estimator, X, y)` uses the second
fitted class by default. The default `response_method="auto"` prefers
available probabilities and uses decision margins otherwise. Choosing the
first class uses the first probability column or negates the margins.

For precomputed rates, construct `DetCurveDisplay(fpr=..., fnr=...)` with
Float64 vectors or one-column matrices of equal length. It owns copies of
the arrays and accepts an optional `name` and printable `pos_label`.
`plot(name=...)` clips the stored rates to Float64 epsilon and one minus
epsilon before rendering, as in scikit-learn. NaN coordinates break the
line. Plots use fixed axes and native styling. Calling `plot` again
replaces the optional `figure_` snapshot, which exposes `to_svg()` and
`savefig("path.svg")`.

The transform uses Numax's scalar `erfinv` and refines extreme tails against
`erfc` using the original probability to recover precision lost in
`1 - 2p`. Numax's direct `norm.ppf` currently imports MAX tensor helpers
that require a newer tile-tensor API than the locked toolchain provides.
The parity test checks clipped endpoints, NaN gaps, percentage ticks and
transformed curve points within `1e-10` absolute in standard normal units.

After [assembling dependencies](#validation), build the probe with the locked
toolchain and run the comparison with pinned scikit-learn and Matplotlib.

```bash
mkdir -p builds/metrics/det-display
mojo build -O1 --fp-mode=contract=off -I builds/deps \
    tests/metrics/det_curve_display.mojo -o builds/metrics/det-display/det_curve_display
python tests/metrics/det_curve_display_parity.py \
    builds/metrics/det-display/det_curve_display builds/metrics/det-display/det_curve_display_svg
```

## Confusion counts at thresholds

`confusion_matrix_at_thresholds` returns a named record whose five vectors
have the same length. Each distinct score at a nonzero-weight row defines a
threshold. A score equal to or greater than the threshold predicts the positive
label. Multiclass targets require an explicit `pos_label` and count every
other label as negative. Empty inputs and all-zero weights raise `ValueError`.

The threshold vector keeps the score dtype. Omitting `sample_weight` also
keeps the score dtype for counts. Passing the keyword selects the Float64
count overload, including when the optional weight is empty. Supply weights as
a rank-one Float64 array or view.

For cross-validation, use `make_scorer` with a decision-function response
and a callback that reduces the counts to a scalar at a fixed cutoff.
The [weighted accuracy example](../../tests/metrics/scorer_factory.mojo)
uses zero as the cutoff and fold-local scorer weights.

The [threshold parity probe](../../tests/metrics/threshold_confusion_parity.py)
checks result order, counts, ties, signed weights, strided Float32 scores,
label types, and input validation against the pinned scikit-learn revision.
The fixtures use exact counts and Float32-to-Float64 conversions, with the
shared comparison tolerance of `1e-14` absolute.

After [assembling dependencies](#validation), build the threshold and scorer
probes with the locked toolchain. Run the comparisons with the Python
environment containing the pinned scikit-learn build.

```bash
mkdir -p builds/metrics/threshold-confusion
for probe in threshold_confusion scorer_factory; do
    mojo build -O3 --fp-mode=contract=off -I builds/deps \
        "tests/metrics/$probe.mojo" -o "builds/metrics/threshold-confusion/$probe"
    python "tests/metrics/${probe}_parity.py" "builds/metrics/threshold-confusion/$probe"
done
```

## Evaluating metrics at thresholds

`metric_at_thresholds` calls a metric once per distinct observed score. It
drops zero-weight rows and passes the remaining truth, predictions, and
optional Float64 weights in descending score order. Rows with tied scores keep
their input order. Predictions contain 1 where the score is at least the
threshold and 0 elsewhere. The callback controls how it interprets the original
target labels. Empty inputs and all-zero weights raise `ValueError`. The
pinned scikit-learn implementation raises `IndexError` for empty inputs.

The callback receives three positional arguments. Use a closure to capture
options such as `normalize` in place of scikit-learn's `metric_params`
dictionary. Numeric truth and predictions are rank-one arrays of the target
dtype. `List[Int]` and string truth are passed as lists of their label type,
with an Int64 prediction vector. A one-column `StringTarget` is passed as a
`List[String]`. Scores use Float32 or Float64 and the returned thresholds
retain that dtype. Score, numeric target and weight arrays accept vectors or
one-column matrices and honor their input strides.

`ThresholdMetric.metric_values` is a `List` of the callback's return type,
so scalar results keep their type and tuple results keep their fields.
`ThresholdMetric.thresholds` is a rank-one NuMojo array in the same order.

```mojo
from moxie.metrics import accuracy_score, metric_at_thresholds
from numojo import NDArray, array

comptime Labels = NDArray[DType.int64]
comptime Weights = Optional[NDArray[DType.float64]]

def main() raises:
    var truth = array[DType.int64]([0, 0, 1, 1], [4])
    var scores = array[DType.float64]([0.1, 0.4, 0.35, 0.8], [4])
    var normalize = False

    def accuracy(y: Labels, prediction: Labels, weights: Weights) raises {
        normalize
    } -> Float64:
        return accuracy_score(y, prediction, normalize=normalize, sample_weight=weights)

    var curve = metric_at_thresholds(truth, scores, accuracy)
    print(curve.metric_values[0])  # 3.0 at threshold 0.8
```

The [scorer composition](../../tests/metrics/scorer_factory.mojo) reduces
the curve to mean accuracy and uses it with `make_scorer`, decision-function
responses and fold-local sample weights. The
[threshold parity probe](../../tests/metrics/threshold_metric_parity.py)
checks results and errors against pinned scikit-learn. It compares threshold
and metric values with `1e-14` absolute tolerance for the small fixtures.

After [assembling dependencies](#validation), run the focused probes with the
locked Mojo toolchain and the Python environment containing pinned scikit-learn.

```bash
mkdir -p builds/metrics/metric-at-thresholds
for probe in threshold_metric scorer_factory; do
    mojo build -O3 --fp-mode=contract=off -I builds/deps \
        "tests/metrics/$probe.mojo" -o "builds/metrics/metric-at-thresholds/$probe"
    python "tests/metrics/${probe}_parity.py" "builds/metrics/metric-at-thresholds/$probe"
done
```

## Top-k and area scores

Multiclass top-k takes a score matrix with one column per class in ascending
label order. Tied scores favor the greater class index. Supply `labels` as a
typed list in column order when a fold omits classes. With two classes,
top-k takes positive-class scores. Top-1 uses a strict threshold at 0.5 when
all scores are in [0, 1], or at zero when any score is outside that interval.
Top-k emits `UndefinedMetricWarning` on stderr when `k` is at least the number
of classes. A zero weight total raises an error for normalized scores and is
accepted for weighted counts. Nonfinite top-k weights follow IEEE arithmetic.

Multiclass ROC AUC takes a finite Float32 or Float64 probability matrix
with at least three columns. Rows must sum to one within the oracle's
absolute and relative tolerances. Moxie accumulates these sums in Float64.
The columns follow ascending label order. Supply `labels` in that same order
when a test fold omits classes. For NDArray targets, `labels` uses the target
dtype. Both strategies support `average="macro"` (default) and
`average="weighted"`. One-vs-rest also supports `average="micro"` and
sample weights. A missing class produces a warning and NaN in one-vs-rest
per-class and macro results. The weighted average excludes zero-support
classes. One-vs-one uses observed class pairs and accepts unweighted
samples. With no observed pairs, macro averaging returns NaN silently and
weighted averaging raises a zero-division error. Multiclass scores accept the
full area with `max_fpr=None` or `max_fpr=1.0`.

For multiclass top-k and one-vs-rest ROC AUC in a `TypedScorer`, pass the
full probability matrix, a typed list of fitted classes and sample-weight
metadata. For binary ranking, pass a vector of positive-class probabilities
or decision values. See the
[weighted GaussianNB composition](../../tests/metrics/ranking_scorer.mojo).

Multiclass average precision takes finite Float32 or Float64 scores with
one column per observed class, ordered by ascending label. Scores may be
probabilities or decision values. It supports macro, weighted, micro and
samples averaging. Each row contains one positive decision. Use
`average_precision_score_raw` for a Float64 vector in score-column order.
For multiclass targets, omit `pos_label`. Numeric targets also accept
an explicit positive indicator of 1 in the target dtype, such as
`pos_label=Int64(1)`.
Pass the full probability matrix and held-out Float64 weights in a
`TypedScorer`. Each evaluation fold must contain the fitted classes, since
the reference determines score columns from the observed labels. With no
positive samples after zero-weight rows are removed, a class contributes
zero and emits a warning. The support-weighted mean skips that class.

For multilabel ROC AUC and average precision, pass matching rank-two
indicator and score arrays with at least two columns. Scores can be
positive-class probabilities or decision values. Set `average="macro"`
(the default) for an unweighted mean over label columns, `"weighted"`
for the mean weighted by label support, `"micro"` to pool all label decisions,
or `"samples"` to compute a score per row and average. Sample weights
weight that final row average in samples mode. In micro mode each decision
inherits its row's weight. The native API requires a rank-one Float64 weight
array, and the raw entry points return per-label values in input column order.

Average precision fixes the multilabel positive indicator at 1. ROC AUC
supports 0/1 and −1/1 indicators and standardized partial scores via
`max_fpr` on both scalar and raw entry points. A constant ROC target slice
produces a warning and NaN. A weighted mean excludes zero-support labels and
returns zero when total support is within `1e-8` of zero. Samples mode
excludes zero-weight scores from the final reduction, raises on a zero sum
of weights and uses IEEE arithmetic for nonfinite averaging weights.

The three sample-wise multilabel metrics take matching rank-two NuMojo
arrays with one column per label. Targets use Int32, Int64, Float32 or Float64
indicators, including the reference's two-integer-value encoding in which
nonzero means relevant. Scores use finite Float32 or Float64 values.
Coverage error and ranking loss require at least two columns. Label ranking
average precision also accepts a single binary column. Samples with no
relevant labels contribute zero to coverage. Samples with no relevant or
no irrelevant labels contribute one to label ranking average precision and
zero to label ranking loss.

The optional Float64 weights must be rank one with one value per sample.
Coverage and loss raise an error when weights sum to zero. Label ranking
average precision uses IEEE division for a zero total. Floating-point
arithmetic widens to Float64 throughout and follows IEEE propagation without
NumPy runtime warnings. A `TypedScorer` can use positive-class scores from
each output, such as `ClassifierChain.predict_proba`, and pass held-out row
weights as scorer metadata. See the
[weighted classifier-chain composition](../../tests/metrics/multilabel_ranking.mojo).

DCG and NDCG accept matching rank-two NuMojo arrays with at least two
columns. Rows are queries and columns are documents. Relevance may be
Int64, Float32, or Float64. Predicted scores are Float32 or Float64.
Relevance and scores must be finite. DCG accepts signed relevance.
NDCG requires nonnegative relevance. Both return Float64, accept a
rank-one Float64 sample-weight vector, and raise `ZeroDivisionError` for
a zero weight total. Nonfinite weights follow IEEE arithmetic. Arithmetic
does not emit NumPy runtime warnings.

Set `k` to a positive integer to score only the top ranks, or leave it
unset to use every column. The default tie handling averages relevance
over the entire tied group, including documents beyond the cutoff.
Set `ignore_ties=True` when scores are unique within each row. If a tie
does occur with this flag, the native sort favors later columns
deterministically. The reference's fast path uses NumPy's unstable
sort, whose tie order can vary. DCG accepts a finite positive
`log_base` as in the reference, including 1 for a zero discount.
The classifier-chain composition above also demonstrates weighted NDCG.

## Numerical operations

Numax `core.sorting.argsort` uses MAX tensors and returns ascending indices.
NuMojo `argsort` also returns ascending indices. Reversing ascending indices
would reverse tied samples and change weighted accumulation order. The Mojo
standard library sort orders a compact list of score/index pairs by decreasing
score and increasing index. The owner-local scan groups ties and accumulates
both weighted counts in one pass. Threshold confusion uses the final
totals to recover true negatives and false negatives from these counts.
A separate Numax `stats.cumsum` for each count would materialize both per-row
weight sequences and both prefix arrays.
The curve construction and trapezoidal integration use Float64 arithmetic.

DET searches the retained threshold counts directly. Numax
`core.sorting.searchsorted` copies tensor storage to the host, and NuMojo's
scalar `searchsorted` needs separate contiguous count arrays. Top-k ranks
the true class by counting scores that outrank it in a linear row scan.
Numax `core.sorting.top_k` requires static dimensions and materializes both
values and indices. NuMojo axis-wise `argsort` also materializes indices for
every class. The row scan handles runtime dimensions and tie order directly
without a per-row sort buffer.

Multiclass ROC AUC reuses the binary threshold and integration path.
One-vs-rest reuses a single column buffer, one-vs-one gathers two columns
for one observed pair at a time, and micro averaging pools all score cells
in row order before sorting. Probability validation checks finiteness and
sums in one pass through the original strided rows. Numax
`core.rowwise.sum_axis` requires a row-major MAX tensor and a separate
output. NuMojo's general axis reduction has the documented shared storage
exclusions, and `moxie.utils.extmath.sum_axis2d` would allocate a row-sum vector and
round the output to the input dtype.

Multiclass average precision uses the same binary threshold scan with
class codes. Macro, weighted and raw scores construct one column of
indicators at a time, and samples averaging constructs one row at a time.
This avoids the dense one-hot target allocated by the reference. Micro
averaging pools all decisions in input row order to preserve tie order.

Multilabel coverage uses two linear scans per row to find the lowest relevant
score and count labels at or above it. Label ranking average precision and
loss reuse the Mojo sort with a single row-sized buffer. They consume tied
groups directly, so neither Numax `core.sorting.argsort` nor NuMojo
`argsort` needs to materialize an additional index array. Conventional
zero-one targets are recognized during the score scan. Other target encodings
use the shared target-kind check.

Multilabel macro, weighted and raw scores reuse a column-sized buffer to
feed the binary threshold code. Samples mode reuses a row-sized buffer.
Micro pools cells in row order to preserve tie order. NuMojo `reshape`
can allocate and excludes the required weight expansion. Numax
`core.rowwise.sum_axis` requires row-major tensor storage, and
NuMojo's `mean` does not implement weighted masking of undefined scores.
The owner-local reduction reads weights and skips zero-weight values before
multiplying.

Discounted gain reuses the standard-library sort and a row-sized
score/index buffer. The default path consumes each tie group in
ascending input-column order and fuses the gain and discount reductions.
The ideal NDCG pass sorts relevance using the same buffer. NuMojo
`argsort(a, axis)` materializes array-sized indices, and Numax
`core.sorting.argsort` takes a MAX tensor. The row buffer works with
strided inputs and avoids a matrix-sized indexed gather. Rank discounts
use Numax `core.libm.log` in Float64 once per metric call.

## Named ranking scorers

Use `get_scorer[Estimator]("roc_auc")` or
`check_scoring(estimator, scoring="average_precision")` to select a ranking
scorer. The names `roc_auc`, `average_precision`, and `top_k_accuracy` prefer
an estimator's `DecisionFunction` trait and use
`ProbabilityPredictor` when that trait is absent. Mojo resolves capabilities
from the estimator type. Errors from the selected response method propagate.
Decision values use Float32 or Float64 NuMojo arrays with rank one for binary
margins or rank two for class or multilabel scores. For a binary probability
matrix, `roc_auc` and `top_k_accuracy` use the second class column. An
unqualified `roc_auc` scores binary and dense multilabel targets. Use a
multiclass ROC AUC name for multiclass targets. `top_k_accuracy` uses `k=2` and
evaluates against the class set present in the scored fold. For two classes
it emits the reference undefined-metric warning and yields 1 for nonzero
total sample weight.

`average_precision` uses numeric label `1` as the binary positive label.
When it is the first class, the scorer selects the first probability column
or negates binary margins. It reads ordered classes through `ClassifierClasses`
when the estimator exposes them in the scoring target representation.
Otherwise a binary fold must contain both classes, and the scorer assumes
sorted class order. Multiclass and dense multilabel scores use macro averaging.
Multiclass score columns follow the sorted labels in the scored fold, which
must contain every class. Dense multilabel probabilities use one positive-class
column per output. Use `make_scorer` with an explicit metric and response for a
custom positive label or averaging rule.

### Named ROC AUC scorers

Use `get_scorer[Estimator]("roc_auc_ovr")` or select the name through
`check_scoring`. The registry has four probability-based names:
`roc_auc_ovr`, `roc_auc_ovo`, `roc_auc_ovr_weighted`, and
`roc_auc_ovo_weighted`. The weighted variants average by class support for
one-vs-rest and by pair prevalence for one-vs-one.
For multiclass targets, only the one-vs-rest variants accept sample weights.
Each multiclass evaluation fold must contain every fitted class. To score
folds with missing classes, use `make_scorer` with a metric callback that
supplies explicit `labels` to `roc_auc_score`.

These scorers require the Mojo `ProbabilityPredictor` trait and Float32 or
Float64 NuMojo probability matrices. For binary targets, they all use the
positive-class column. For dense multilabel targets, they accept a matrix of
positive-class probabilities with one column per output. Scikit-learn also
accepts a list of per-output class-probability matrices. Optional fold weights
go through `score_metadata`. See the
[registry parity commands](classification.md#validation).

## Validation

With the locked Mojo 1.0.0 / MAX 26.5.0 toolchain and live assembly inputs:

```bash
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -I builds/deps tests/metrics/ranking.mojo -o builds/metrics/ranking
mojo build -I builds/deps tests/metrics/ranking_scorer.mojo -o builds/metrics/ranking_scorer
python tests/metrics/ranking_parity.py builds/metrics/ranking builds/metrics/ranking_scorer
mojo build -I builds/deps tests/metrics/multilabel_ranking.mojo -o builds/metrics/multilabel_ranking
python tests/metrics/multilabel_ranking_parity.py builds/metrics/multilabel_ranking
mojo build -I builds/deps tests/metrics/discounted_gain.mojo -o builds/metrics/discounted_gain
python tests/metrics/discounted_gain_parity.py builds/metrics/discounted_gain
```

Run the comparison with the Python environment containing the pinned
scikit-learn build. The comparison covers thresholds, pruning, ties, signed
and zero weights, strided scores, string and large Int64 labels, warnings,
partial AUC, invalid inputs, multiclass averaging and label order, and
weighted cross-validation with a missing class in a top-k and ROC AUC test
fold. Float64 cases use an absolute tolerance of
`1e-14` for reduction-order differences. The unweighted Float32
precision-recall and scalar cases allow `5e-8` on precision, recall and area
scores for the reference's Float32 divisions.
The multilabel comparison uses the same tolerances, with `5e-8` for label
ranking average precision with Float32 scores and average precision computed
from unweighted Float32 threshold slices. It covers maximal tied ranks,
reversed strides on both axes, alternate indicator values, degenerate rows
and columns, signed weights, partial ROC AUC, invalid inputs and weighted
classifier-chain cross-validation.

The discounted gain comparison uses an absolute tolerance of `1e-14` for
Float64 discounting and reduction-order differences. It covers ties across
the cutoff, a perfect ranking, zero relevance, fractional relevance,
signed weights, reversed strides, and invalid inputs. The classifier-chain
comparison includes weighted NDCG at cutoff 2.

The ranking comparison checks multiclass average precision for all four
averages, sorted numeric and string label order, zero-weight class support,
ties in non-probability scores, and a reversed row stride. Unweighted
Float32 threshold slices and mixed-average fixtures allow an absolute
tolerance of `5e-8` for the reference's Float32 arithmetic. The
weighted GaussianNB scorer is checked on all three folds at `1e-14`.
