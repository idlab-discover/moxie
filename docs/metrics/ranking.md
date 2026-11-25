# Dense ranking metrics

The following functions are available from `moxie.metrics`.

| Function | Result and options |
| --- | --- |
| `roc_curve(y_true, y_score)` | `RocCurve` with `fpr`, `tpr` and descending `thresholds`. The first threshold is positive infinity. `drop_intermediate=True` removes redundant points. |
| `precision_recall_curve(y_true, y_score)` | `PrecisionRecallCurve` with `precision`, `recall` and ascending `thresholds`. The final precision and recall are 1 and 0, with no corresponding threshold. Set `drop_intermediate=True` to prune redundant points. |
| `det_curve(y_true, y_score)` | `DetCurve` with `fpr`, `fnr` and ascending `thresholds`. The highest threshold can be positive infinity. Set `drop_intermediate=True` to prune points inside runs of constant true-positive counts. |
| `roc_auc_score(y_true, y_score)` | Float64 area under the ROC curve. The greater label is positive. Set `max_fpr` in (0, 1] for standardized partial area. |
| `average_precision_score(y_true, y_score)` | Float64 average precision using recall increments as weights. The default positive label is 1. |
| `top_k_accuracy_score(y_true, y_score)` | Float64 fraction of samples whose true class is among the `k` highest-scored classes. The default is `k=2`. Set `normalize=False` for the weighted count. |
| `auc(x, y)` | Float64 trapezoidal area. The x coordinates must be monotonic in either direction and contain at least two points. |

The curve functions infer positive label 1 from `{0, 1}` or `{-1, 1}`
and their nonempty subsets. Pass `pos_label` explicitly for other domains,
including string domains and one-vs-rest ROC or precision-recall curves from
multiclass labels. Average precision also accepts `pos_label`. DET requires
exactly two observed classes. ROC AUC and average precision accept binary
targets in this API.

Targets use an Int64, Float32 or Float64 NuMojo vector or one-column matrix,
`List[Int]`, `List[String]`, or a one-column `StringTarget`. Floating
labels must represent integers in the Int64 range. Binary scores use a finite
Float32 or Float64 NuMojo vector or one-column matrix. The coordinates for
`auc` accept those same float dtypes and shapes. Curves return named Float64
arrays, and arithmetic widens to Float64, including for Float32 inputs.
Warnings for absent classes go to stderr. Undefined ROC axes and ROC AUC
for a one-class target return NaN. If DET weights yield a zero class total,
the rate uses IEEE division without a NumPy runtime warning.

All metrics except `auc` accept an optional Float64 sample-weight vector.
Zero-weight rows do not contribute thresholds or counts. All-zero and nonfinite
weights raise errors in threshold-based metrics. Tied scores are grouped
before calculating rates, and the sort preserves input order within ties.
Inputs are read through their NuMojo strides.

Multiclass top-k takes a score matrix with one column per class in ascending
label order. Tied scores favor the greater class index. Supply `labels` as a
typed list in column order when a fold omits classes. With two classes,
top-k takes positive-class scores. Top-1 uses a strict threshold at 0.5 when
all scores are in [0, 1], or at zero when any score is outside that interval.
Top-k emits `UndefinedMetricWarning` on stderr when `k` is at least the number
of classes. A zero weight total raises an error for normalized scores and is
accepted for weighted counts. Nonfinite top-k weights follow IEEE arithmetic.

For a `TypedScorer`, forward the scorer's sample-weight metadata.
For multiclass top-k, pass the estimator's full probability matrix and a
typed list of its fitted classes. For binary ranking, pass a vector of
positive-class probabilities or decision values. See the
[weighted GaussianNB composition](../../tests/metrics/ranking_scorer.mojo).

## Numerical operations

Numax `core.sorting.argsort` uses MAX tensors and returns ascending indices.
NuMojo `argsort` also returns ascending indices. Reversing ascending indices
would reverse tied samples and change weighted accumulation order. The Mojo
standard library sort orders a compact list of score/index pairs by decreasing
score and increasing index. The owner-local scan groups ties and accumulates
both weighted counts in one pass. A separate Numax `stats.cumsum` for each
count would materialize both per-row weight sequences and both prefix arrays.
The curve construction and trapezoidal integration use Float64 arithmetic.

DET searches the retained threshold counts directly. Numax
`core.sorting.searchsorted` copies tensor storage to the host, and NuMojo's
scalar `searchsorted` needs separate contiguous count arrays. Top-k ranks
the true class by counting scores that outrank it in a linear row scan.
Numax `core.sorting.top_k` requires static dimensions and materializes both
values and indices. NuMojo axis-wise `argsort` also materializes indices for
every class. The row scan handles runtime dimensions and tie order directly
without a per-row sort buffer.

## Validation

With the locked Mojo 1.0.0 / MAX 26.5.0 toolchain and live assembly inputs:

```bash
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -I builds/deps tests/metrics/ranking.mojo -o builds/metrics/ranking
mojo build -I builds/deps tests/metrics/ranking_scorer.mojo -o builds/metrics/ranking_scorer
python tests/metrics/ranking_parity.py builds/metrics/ranking builds/metrics/ranking_scorer
```

Run the comparison with the Python environment containing the pinned
scikit-learn build. The comparison covers thresholds, pruning, ties, signed
and zero weights, strided scores, string and large Int64 labels, warnings,
partial AUC, invalid inputs, and weighted cross-validation with a missing
class in a top-k test fold. Float64 cases use an absolute tolerance of
`1e-14` for reduction-order differences. The unweighted Float32
precision-recall and scalar cases allow `5e-8` on precision, recall and area
scores for the reference's Float32 divisions.
