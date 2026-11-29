"""Int32 classification metrics and scorer composition with native estimators."""
from moxie.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, get_scorer, hamming_loss, log_loss,
    matthews_corrcoef, roc_auc_score, zero_one_loss, NamedScorer,
)
from moxie.model_selection import DenseSupervisedAdapter, ErrorPolicy, cross_val_predict, cross_val_score
from moxie.linear_model import LogisticRegression
from moxie.svm import SVC
from numojo import NDArray, Shape, Strides, array
from std.testing import assert_false, assert_raises

comptime Labels = NDArray[DType.int32]
comptime Dense = NDArray[DType.float64]
comptime ListModel = SVC[Int32]
comptime ListAdapter = DenseSupervisedAdapter[ListModel, List[Int32], S=NamedScorer[ListModel]]
comptime ArrayModel = LogisticRegression[DType.float64, DType.int32]
comptime ArrayAdapter = DenseSupervisedAdapter[ArrayModel, Labels, S=NamedScorer[ArrayModel]]


def emit[T: Writable & Copyable](name: String, values: List[T]) raises:
    var line = name.copy()
    for value in values:
        line += String(" ", value)
    print(line)


def check_metrics() raises:
    var backing = array[DType.int32]([16777217, -2147483648, 16777216, 16777217], [4, 1])
    var truth = backing.view_with_layout(Shape(4, 1), Strides(-1, 1), 3)
    var prediction = array[DType.int32]([16777217, 16777217, -2147483648, 16777216], [4])
    var weights = array[DType.float64]([1, 2, 3, 4], [4])
    print("accuracy", accuracy_score(truth, prediction, sample_weight=weights.view()))
    print("balanced", balanced_accuracy_score(truth, prediction, sample_weight=weights.view()))
    print("f1", f1_score(truth, prediction, average="macro", sample_weight=weights.view()))
    print("matthews", matthews_corrcoef(truth, prediction, sample_weight=weights.view()))
    var cells: NDArray[DType.int64] = confusion_matrix(truth, prediction)
    emit("confusion", cells.tolist())

    var indicator = array[DType.int32]([1, 0, 0, 1, 1, 1, 0, 1], [4, 2])
    var estimated = array[DType.int32]([1, 0, 1, 0, 1, 1, 1, 1], [4, 2])
    var scores = array[DType.float64]([0.6, 0.4, 0.2, 0.8, 0.4, 0.6, 0.5, 0.5], [4, 2])
    print("subset", accuracy_score(indicator, estimated, sample_weight=weights.view()))
    print("hamming", hamming_loss(indicator, estimated, sample_weight=weights.view()))
    print("zero_one", zero_one_loss(indicator, estimated, sample_weight=weights.view()))
    print("multilabel_ap", average_precision_score(indicator, scores, sample_weight=weights.view()))
    print("multilabel_auc", roc_auc_score(indicator, scores, sample_weight=weights.view()))
    print("multilabel_log_loss", log_loss(indicator, scores, sample_weight=weights.view()))

    with assert_raises(contains="expected binary or multiclass targets"):
        _ = balanced_accuracy_score(indicator, estimated)
    with assert_raises(contains="inconsistent numbers of samples"):
        _ = accuracy_score(truth, array[DType.int32]([1], [1]))


def main() raises:
    check_metrics()
    var X = array[DType.float64](
        [2.2, -3.1, 1.23, 0.31, -2.4, -1.28, 3.3, 1.08, -2.2, 2.4, -1.18, -0.23],
        [12, 1],
    )
    var labels: List[Int32] = [1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0]
    var y = array[DType.int32](labels, [len(labels)])
    var weights = array[DType.float64]([2, 1, 3, 1, 2, 3, 4, 2, 1, 5, 2, 1], [12])
    var svc = ListModel(kernel="linear", tol=1e-8)
    var list_adapter = ListAdapter(n_splits=3, scoring=get_scorer[ListModel]("f1"))
    for name in ["f1", "roc_auc", "average_precision", "adjusted_rand_score"]:
        var result = cross_val_score[ListAdapter](
            svc, X, labels, list_adapter, scoring=get_scorer[ListModel](name),
            fit_metadata=weights.view(), score_metadata=None, error_score=ErrorPolicy(True, 0),
        )
        emit("svc_" + name, result.tolist())
    var list_prediction: List[Int32] = cross_val_predict[ListAdapter](svc, X, labels, list_adapter)
    emit("svc_predict", list_prediction)
    assert_false(svc.__sklearn_is_fitted__())

    var logistic = ArrayModel(tol=1e-10)
    var array_adapter = ArrayAdapter(n_splits=3, scoring=get_scorer[ArrayModel]("balanced_accuracy"))
    for name in ["balanced_accuracy", "neg_log_loss", "neg_brier_score"]:
        var result = cross_val_score[ArrayAdapter](
            logistic, X, y, array_adapter, scoring=get_scorer[ArrayModel](name),
            fit_metadata=weights.view(), score_metadata=weights.view(),
            error_score=ErrorPolicy(True, 0),
        )
        emit("logistic_" + name, result.tolist())
    var array_prediction: Labels = cross_val_predict[ArrayAdapter](logistic, X, y, array_adapter)
    emit("logistic_predict", array_prediction.tolist())
    assert_false(logistic.__sklearn_is_fitted__())
