# Metrics (`moxie.metrics`, mirrors `sklearn.metrics`)

Native Mojo classification, regression, ranking, probability, clustering and
pairwise metrics, the five plotting displays (rendered to SVG), and the scorer
registry. Inputs are dense: NuMojo `NDArray` vectors or matrices (Boolean,
Int32, Int64, Float32 or Float64 depending on the metric), `List[Int]`,
`List[String]`, or the shared `moxie.utils.multiclass.StringTarget`. Strided
views are read in logical order. Scalar results are `Float64`. Sample weights
are an optional rank-one `NDArray[DType.float64]`. Sub-modules
`moxie.metrics.cluster` and `moxie.metrics.pairwise` mirror sklearn's.

## Public API

| Name | Status | Key notes |
| --- | --- | --- |
| `accuracy_score`, `zero_one_loss`, `hamming_loss` | implemented | Single-label and dense multilabel; `normalize=False` for weighted counts. |
| `balanced_accuracy_score` | implemented | `adjusted=True` supported; NaN recalls skipped silently. |
| `confusion_matrix` | implemented | Int64 counts; Float64 when `sample_weight` or `normalize` is passed (even if empty). |
| `multilabel_confusion_matrix` | implemented | `(n, 2, 2)`; `samplewise=True`; Int64 unless `sample_weight` is passed. |
| `precision_score`, `recall_score`, `f1_score`, `fbeta_score` | implemented | Averages `binary` (default), `micro`, `macro`, `weighted`, `samples`. |
| `precision_recall_fscore_support` | implemented | Returns `ClassificationScores` (per label) or `AveragedClassificationScores` when `average` is given. |
| `jaccard_score` | implemented | Same averages; `jaccard_score_raw` for `average=None`. |
| `classification_report` | implemented | Text; `classification_report_dict` returns a typed `ClassificationReport`. |
| `cohen_kappa_score` | implemented | `weights="linear"`/`"quadratic"`, `replace_undefined_by`. |
| `matthews_corrcoef` | implemented | Binary and multiclass. |
| `class_likelihood_ratios` | implemented | Returns `Tuple[Float64, Float64]`; typed `replace_undefined_by` tuple. |
| `hinge_loss` | implemented | Binary and multiclass decisions; `labels` for missing classes. |
| `log_loss`, `d2_log_loss_score` | implemented | Vector/one-column positive-class or per-class probability matrices; typed `labels`. |
| `brier_score_loss`, `d2_brier_score` | implemented | `scale_by_half` `None`/`True`/`False`; `pos_label`, `labels`. |
| `roc_curve`, `precision_recall_curve`, `det_curve` | implemented | Return `RocCurve`, `PrecisionRecallCurve`, `DetCurve` records; `drop_intermediate`. |
| `confusion_matrix_at_thresholds` | implemented | Returns `ThresholdConfusionMatrix` (`tns`, `fps`, `fns`, `tps`, `thresholds`). |
| `metric_at_thresholds` | implemented | Typed Mojo callback; returns `ThresholdMetric`. Captures replace `metric_params`. |
| `roc_auc_score` | implemented | Binary (`max_fpr`), multiclass `ovr`/`ovo`, multilabel; `roc_auc_score_raw` for `average=None`. |
| `average_precision_score` | implemented | Binary, multiclass, multilabel; `average_precision_score_raw` for `average=None`. |
| `top_k_accuracy_score` | implemented | `k=2` default; `labels` for missing classes. |
| `auc` | implemented | Trapezoidal area over monotonic x. |
| `coverage_error`, `label_ranking_average_precision_score`, `label_ranking_loss` | implemented | Dense multilabel indicators. |
| `dcg_score`, `ndcg_score` | implemented | `k`, `ignore_ties`, `log_base` (DCG). |
| `mean_absolute_error`, `mean_squared_error`, `root_mean_squared_error`, `median_absolute_error`, `mean_absolute_percentage_error`, `mean_squared_log_error`, `root_mean_squared_log_error`, `mean_pinball_loss`, `r2_score`, `explained_variance_score`, `d2_absolute_error_score`, `d2_pinball_score` | implemented | Multioutput via `output_weight` or `"variance_weighted"`; `*_raw` variants for `multioutput="raw_values"`. |
| `max_error`, `mean_tweedie_deviance`, `mean_poisson_deviance`, `mean_gamma_deviance`, `d2_tweedie_score` | implemented | Single output only; `max_error` takes no weights. |
| `adjusted_rand_score`, `rand_score`, `fowlkes_mallows_score`, `pair_confusion_matrix` | implemented | Partitions may use different label representations. |
| `mutual_info_score`, `adjusted_mutual_info_score`, `normalized_mutual_info_score`, `homogeneity_score`, `completeness_score`, `v_measure_score`, `homogeneity_completeness_v_measure` | implemented | Four `average_method`s; `mutual_info_score(contingency=...)` overload. |
| `calinski_harabasz_score`, `davies_bouldin_score` | implemented | Float64 accumulation; direct row differences. |
| `silhouette_score`, `silhouette_samples` | implemented | Named metrics, `"precomputed"` or a Mojo callback; `sample_size`/`random_state`. |
| `consensus_score` | implemented | Jaccard or a Mojo similarity callback; Hungarian matching. |
| `cluster` (sub-module) | implemented | Also exports `contingency_matrix`, `entropy`, `expected_mutual_information`. |
| `pairwise_distances` | implemented | Metrics in the table below or a Mojo callback; always Float64. |
| `euclidean_distances`, `nan_euclidean_distances` | implemented | Keep Float32 for two Float32 operands. |
| `pairwise_kernels` | implemented | Kernels below or a Mojo callback; always Float64. |
| `pairwise_distances_argmin`, `pairwise_distances_argmin_min`, `pairwise_distances_chunked` | not implemented | |
| `DistanceMetric` | not implemented | Distance kernels exist internally in the neighbors engine only. |
| `ConfusionMatrixDisplay`, `RocCurveDisplay`, `PrecisionRecallDisplay`, `DetCurveDisplay`, `PredictionErrorDisplay` | implemented | `from_predictions`, `from_estimator`, direct construction + `plot`; `figure_` is a native SVG with `to_svg()`/`savefig(path)`. Single-curve only. |
| `get_scorer`, `get_scorer_names`, `make_scorer`, `check_scoring` | implemented | Typed scorers (`NamedScorer`/`ClassificationScorer`, `MetricScorer`, `MultiMetricScorer`); code lives in `moxie.model_selection`. |

`moxie.metrics.pairwise` additionally exports `manhattan_distances`,
`cosine_distances`, `cosine_similarity`, `haversine_distances`, the
`paired_*` distances, and `linear_kernel`, `polynomial_kernel`,
`sigmoid_kernel`, `rbf_kernel`, `laplacian_kernel`, `additive_chi2_kernel`,
`chi2_kernel`. Distance metric names: `euclidean`/`l2`/`sqeuclidean`,
`manhattan`/`l1`/`cityblock`, `cosine`, `haversine`, `minkowski` (`p`),
`chebyshev`, `nan_euclidean`, `precomputed`. Kernel names: `linear`,
`poly`/`polynomial`, `sigmoid`, `rbf`, `laplacian`, `cosine`,
`additive_chi2`, `chi2`, `precomputed`.

## Usage

```mojo
from moxie.metrics import balanced_accuracy_score, confusion_matrix, f1_score

def main() raises:
    var truth: List[String] = ["cat", "dog", "cat"]
    var predicted: List[String] = ["cat", "cat", "cat"]
    var labels: List[String] = ["dog", "cat"]
    var counts = confusion_matrix(truth, predicted, labels=labels.copy())  # [[0, 1], [0, 2]]
    print(counts, balanced_accuracy_score(truth, predicted))               # score is 0.5
    print(f1_score(truth, predicted, average="macro"))                     # 0.4
```

Custom scorers are thin Mojo functions taking `(y_true, response, metadata)`:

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

## Differences from scikit-learn

- Return types are fixed at compile time, so options that change sklearn's
  return shape become separate entry points or overloads: `*_raw` for
  `average=None`/`multioutput="raw_values"`, `classification_report_dict` for
  `output_dict=True`, and named records (`ClassificationScores`, `RocCurve`,
  ...) instead of tuples. Passing `sample_weight` (even an empty Optional) or
  `normalize` switches count outputs from Int64 to Float64.
- Multioutput weights use a separate `output_weight` keyword instead of an
  array passed to `multioutput`.
- Label lists (`labels`, `pos_label`) are typed to match the target
  representation. Both targets of a metric must use the same representation,
  except clustering partitions.
- Warnings (`UndefinedMetricWarning`, `UserWarning`) are printed to stderr;
  errors are Mojo `Error`s with `ValueError:`/`ZeroDivisionError:`/`TypeError:`
  prefixes. No Python runtime warnings are emitted for IEEE NaN/inf results.
- Callables (`metric=` in pairwise and silhouette, `metric_func`, consensus
  similarity, scorer callbacks) are Mojo functions or closures with fixed
  signatures; use captures instead of keyword dictionaries.
- Displays render a fixed-style SVG. Matplotlib axes, colormaps, format strings
  and styling keywords have no equivalent; multi-curve and CV display
  factories are not provided.
- Arithmetic widens to Float64 throughout, including for Float32 inputs, and
  avoids integer overflow; results can differ from NumPy's Float32 or pairwise
  reduction order in the last bits.
- Named scorers bind to the estimator type: `get_scorer[Estimator]("f1_macro")`.
  Response methods are chosen from the estimator's traits at compile time.
  Named scorers infer labels from the scored fold; use `make_scorer` with an
  explicit `labels`/`pos_label` when a fold can omit classes or labels are
  strings in binary averaging.

## Known gaps and numerical limits

- No sparse inputs anywhere (targets, scores or pairwise features).
- `DistanceMetric` and the `pairwise_distances_argmin*`/`_chunked` helpers are
  missing; pairwise functions have no `n_jobs`, `dense_output` or cached-norm
  arguments and run serially.
- `pairwise_distances` and `pairwise_kernels` always return Float64 even when
  sklearn would keep Float32; named distance/kernel functions keep Float32 for
  Float32 pairs (except `manhattan`, `haversine`, `laplacian`).
- `multilabel_confusion_matrix` without weights returns Int64 even where
  sklearn returns Float64.
- R²/D² raw outputs for a single sample return one NaN per output; sklearn
  returns a scalar NaN.
- Adjusted mutual information with an all-singleton partition is
  deterministic (one for `average_method="min"`, zero otherwise) where
  sklearn can vary with rounding.
- `ndcg_score`/`dcg_score` with `ignore_ties=True` and actual ties favour later
  columns deterministically; sklearn's unstable sort may differ.
- `metric_at_thresholds` raises `ValueError` on empty input where sklearn
  raises `IndexError`.
- Named likelihood-ratio and partition scorers reject sample weights, as in
  sklearn; the probability ROC AUC names accept weights only for one-vs-rest.
- The `_samples` scorer names require multilabel indicator arrays.

## Internal structure

All code is in `src/moxie/metrics/`: one module per group (`_classification`,
`_confusion`, `_precision_recall`, `_report`, `_ranking`, `_regression`,
`_log_loss`, `_brier`, `_clustering*`, `_silhouette`, `_bicluster`,
`pairwise.mojo`, and `_*_display.mojo`). Pairwise distances reuse the
neighbors engine's row kernels; kernels reuse KernelRidge's implementation.
The scorer registry and factories live in
`families/model_selection/src/moxie/model_selection/` (`_classification_scoring.mojo`,
`_scorer_factory.mojo`) and are re-exported from `moxie.metrics`.

## Notebooks

There are no metrics-specific notebooks; metrics are exercised by the
estimator notebooks of the other families.
