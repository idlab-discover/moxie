"""Classification, regression, ranking and clustering metrics (sklearn.metrics)."""
from moxie.metrics._bicluster import consensus_score
from moxie.metrics._brier import (
    brier_score_loss,
    d2_brier_score,
)
from moxie.metrics._classification import (
    accuracy_score,
    hamming_loss,
    zero_one_loss,
)
from moxie.metrics._clustering import (
    adjusted_rand_score,
    fowlkes_mallows_score,
    pair_confusion_matrix,
    rand_score,
)
from moxie.metrics._clustering_centroids import (
    calinski_harabasz_score,
    davies_bouldin_score,
)
from moxie.metrics._clustering_information import (
    adjusted_mutual_info_score,
    completeness_score,
    homogeneity_completeness_v_measure,
    homogeneity_score,
    mutual_info_score,
    normalized_mutual_info_score,
    v_measure_score,
)
from moxie.metrics._confusion import (
    balanced_accuracy_score,
    class_likelihood_ratios,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
)
from moxie.metrics._confusion_display import (
    ConfusionMatrixDisplay,
    ConfusionMatrixFigure,
)
from moxie.metrics._det_display import (
    DetCurveDisplay,
    DetCurveFigure,
)
from moxie.metrics._discounted_gain import (
    dcg_score,
    ndcg_score,
)
from moxie.metrics._hinge_loss import hinge_loss
from moxie.metrics._log_loss import (
    d2_log_loss_score,
    log_loss,
)
from moxie.metrics._multilabel_ranking import (
    coverage_error,
    label_ranking_average_precision_score,
    label_ranking_loss,
)
from moxie.metrics._precision_recall import (
    AveragedClassificationScores,
    ClassificationScores,
    f1_score,
    fbeta_score,
    jaccard_score,
    jaccard_score_raw,
    multilabel_confusion_matrix,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from moxie.metrics._precision_recall_display import (
    PrecisionRecallDisplay,
    PrecisionRecallFigure,
)
from moxie.metrics._prediction_error_display import (
    PredictionErrorDisplay,
    PredictionErrorFigure,
    PredictionErrorSubsample,
)
from moxie.metrics._ranking import (
    DetCurve,
    PrecisionRecallCurve,
    RocCurve,
    ThresholdConfusionMatrix,
    ThresholdMetric,
    auc,
    average_precision_score,
    average_precision_score_raw,
    confusion_matrix_at_thresholds,
    det_curve,
    metric_at_thresholds,
    precision_recall_curve,
    roc_auc_score,
    roc_auc_score_raw,
    roc_curve,
    top_k_accuracy_score,
)
from moxie.metrics._regression import (
    d2_absolute_error_score,
    d2_absolute_error_score_raw,
    d2_pinball_score,
    d2_pinball_score_raw,
    d2_tweedie_score,
    explained_variance_score,
    explained_variance_score_raw,
    max_error,
    mean_absolute_error,
    mean_absolute_error_raw,
    mean_absolute_percentage_error,
    mean_absolute_percentage_error_raw,
    mean_gamma_deviance,
    mean_pinball_loss,
    mean_pinball_loss_raw,
    mean_poisson_deviance,
    mean_squared_error,
    mean_squared_error_raw,
    mean_squared_log_error,
    mean_squared_log_error_raw,
    mean_tweedie_deviance,
    median_absolute_error,
    median_absolute_error_raw,
    r2_score,
    r2_score_raw,
    root_mean_squared_error,
    root_mean_squared_error_raw,
    root_mean_squared_log_error,
    root_mean_squared_log_error_raw,
)
from moxie.metrics._report import (
    ClassificationReport,
    ClassificationReportRow,
    classification_report,
    classification_report_dict,
)
from moxie.metrics._roc_display import (
    RocCurveDisplay,
    RocCurveFigure,
)
from moxie.metrics._silhouette import (
    silhouette_samples,
    silhouette_score,
)
from moxie.metrics.pairwise import (
    euclidean_distances,
    nan_euclidean_distances,
    pairwise_distances,
    pairwise_kernels,
)
from moxie.model_selection._classification_scoring import (
    ClassificationScorer,
    NamedScorer,
    get_scorer,
    get_scorer_names,
)
from moxie.model_selection._scorer_factory import (
    MetricScorer,
    MultiMetricScorer,
    check_scoring,
    make_scorer,
)
