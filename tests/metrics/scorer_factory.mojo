"""Exercise custom and checked scorers through the public metrics API."""
from std.testing import assert_equal, assert_false, assert_raises

from moxie.linear_model import LogisticRegression
from moxie.metrics import (
    MetricScorer,
    accuracy_score,
    check_scoring,
    cohen_kappa_score,
    confusion_matrix_at_thresholds,
    d2_log_loss_score,
    fbeta_score,
    hinge_loss,
    log_loss,
    make_scorer,
    metric_at_thresholds,
    multilabel_confusion_matrix,
)
from moxie.model_selection import (
    DenseSupervisedAdapter,
    ErrorPolicy,
    IndexSplit,
    KFold,
    cross_val_score,
)
from numojo import Item, NDArray, array

comptime Estimator = LogisticRegression[]
comptime Dense = NDArray[DType.float64]
comptime Labels = NDArray[DType.int64]
comptime Weights = Optional[Dense]


def weighted_fbeta(
    y: Labels, predicted: Labels, weights: Weights
) raises -> Float64:
    return fbeta_score(y, predicted, beta=2, sample_weight=weights)


def weighted_kappa(
    y: Labels, predicted: Labels, weights: Weights
) raises -> Float64:
    return cohen_kappa_score(y, predicted, weights="quadratic", sample_weight=weights)


def false_positive_rate(
    y: Labels, predicted: Labels, weights: Weights
) raises -> Float64:
    var positive: List[Int64] = [1]
    var cells = multilabel_confusion_matrix(y, predicted, labels=positive^, sample_weight=weights)
    var false_positives = cells[Item(0, 0, 1)]
    var negatives = cells[Item(0, 0, 0)] + false_positives
    return false_positives / negatives if negatives != 0 else 0.0


def probabilities(estimator: Estimator, X: Dense) raises -> Dense:
    return estimator.predict_proba(X)


def decisions(estimator: Estimator, X: Dense) raises -> Dense:
    return estimator.decision_function(X)


def weighted_hinge(y: Labels, decision: Dense, weights: Weights) raises -> Float64:
    return hinge_loss(y, decision, sample_weight=weights)


def accuracy_at_zero(y: Labels, decision: Dense, weights: Weights) raises -> Float64:
    var curve = confusion_matrix_at_thresholds(y, decision, sample_weight=weights)
    var last = Item(curve.thresholds.size - 1)
    var total = curve.tps[last] + curve.fps[last]
    if total == 0:
        raise Error("ZeroDivisionError: sample weights sum to zero")
    var correct = curve.fps[last]
    for point in range(curve.thresholds.size):
        var index = Item(point)
        if curve.thresholds[index] < 0:
            break
        correct = curve.tns[index] + curve.tps[index]
    return correct / total


def weighted_accuracy(
    y: Labels, prediction: Labels, weights: Weights,
) raises -> Float64:
    return accuracy_score(y, prediction, sample_weight=weights)


def mean_threshold_accuracy(
    y: Labels, decision: Dense, weights: Weights,
) raises -> Float64:
    var curve = metric_at_thresholds(
        y, decision, weighted_accuracy, sample_weight=weights,
    )
    var total: Float64 = 0
    for value in curve.metric_values:
        total += value
    return total / Float64(len(curve.metric_values))


def probability_loss(
    y: Labels, predicted: Dense, weights: Weights
) raises -> Float64:
    var classes: List[Int64] = [0, 1]
    return log_loss(y, predicted, labels=classes^, sample_weight=weights)


def probability_d2(
    y: Labels, predicted: Dense, weights: Weights
) raises -> Float64:
    var classes: List[Int64] = [0, 1]
    return d2_log_loss_score(y, predicted, labels=classes^, sample_weight=weights)


def failure(y: Labels, predicted: Labels, weights: Weights) raises -> Float64:
    raise Error("metric failure")


def cv_scores[
    R: Movable & Deinitable
](
    name: String,
    model: Estimator,
    X: Dense,
    y: Labels,
    weights: Dense,
    scorer: MetricScorer[Estimator, Dense, Labels, R, Weights],
    folds: List[IndexSplit],
) raises:
    comptime Scorer = MetricScorer[Estimator, Dense, Labels, R, Weights]
    comptime Adapter = DenseSupervisedAdapter[Estimator, Labels, S=Scorer]
    var scores = cross_val_score[Adapter](
        model,
        X,
        y,
        Adapter(scoring=scorer.copy()),
        scorer.copy(),
        folds,
        None,
        weights.copy(),
        error_score=ErrorPolicy(True, 0.0),
    )
    assert_false(model.__sklearn_is_fitted__())
    print(name, scores[Item(0)], scores[Item(1)], scores[Item(2)])


def main() raises:
    var X = array[DType.float64](
        [0, 1, 7, 8, 2, 3, 6, 9, 0.5, 2.5, 7.5, 9.5], [12, 1]
    )
    var y = array[DType.int64]([0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1], [12])
    var weights = array[DType.float64](
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [12]
    )
    var model = Estimator()
    var scorer = make_scorer[Estimator](weighted_fbeta)
    var margin_loss = make_scorer[Estimator](
        weighted_hinge, response_method=decisions, greater_is_better=False,
    )
    var loss = make_scorer[Estimator](
        probability_loss,
        response_method=probabilities,
        greater_is_better=False,
    )
    var positive_loss = make_scorer[Estimator](
        probability_loss, response_method=probabilities
    )
    var folds = List[IndexSplit]()
    var cursor = KFold(3).split(y.shape[0])
    while True:
        var fold = cursor.next()
        if not fold:
            break
        folds.append(fold.take())

    cv_scores("cv_fbeta", model, X, y, weights, scorer, folds)
    var kappa = make_scorer[Estimator](weighted_kappa)
    cv_scores("cv_kappa", model, X, y, weights, kappa, folds)
    var negative_fpr = make_scorer[Estimator](false_positive_rate, greater_is_better=False)
    cv_scores("cv_negative_fpr", model, X, y, weights, negative_fpr, folds)
    cv_scores("cv_hinge", model, X, y, weights, margin_loss, folds)
    var threshold_accuracy = make_scorer[Estimator](
        accuracy_at_zero, response_method=decisions,
    )
    cv_scores("cv_accuracy_at_zero", model, X, y, weights, threshold_accuracy, folds)
    var threshold_mean = make_scorer[Estimator](
        mean_threshold_accuracy, response_method=decisions,
    )
    cv_scores("cv_mean_threshold_accuracy", model, X, y, weights, threshold_mean, folds)
    cv_scores("cv_log_loss", model, X, y, weights, loss, folds)
    cv_scores(
        "cv_d2_log_loss", model, X, y, weights,
        make_scorer[Estimator](probability_d2, response_method=probabilities), folds,
    )
    with assert_raises(contains="NotFittedError"):
        _ = loss.score(model, X, y, None)
    with assert_raises(contains="NotFittedError"):
        _ = margin_loss.score(model, X, y, None)

    var checked = check_scoring(model, scoring=scorer.copy())
    var named = check_scoring(model, scoring="balanced_accuracy")
    var default_scorer = check_scoring(model)
    var explicit_default = check_scoring(model, scoring=None)
    with assert_raises(contains="unknown scorer"):
        _ = check_scoring(model, scoring="missing")
    _ = model.fit(X, y)
    print("checked_negative_fpr", negative_fpr.score(model, X, y, weights.view()))
    print("checked_kappa", kappa.score(model, X, y, weights.view()))
    print("checked_hinge", margin_loss.score(model, X, y, weights.view()))
    print(
        "checked_accuracy_at_zero", threshold_accuracy.score(model, X, y, weights.view()),
    )
    print(
        "checked_mean_threshold_accuracy",
        threshold_mean.score(model, X, y, weights.view()),
    )
    print("checked_custom", checked.score(model, X, y, weights.view()))
    print("checked_name", named.score(model, X, y, None))
    print("checked_default", default_scorer.score(model, X, y, weights.view()))
    assert_equal(
        explicit_default.score(model, X, y, None),
        model.score(X, y),
    )
    assert_equal(
        loss.score(model, X, y, weights.view()),
        -positive_loss.score(model, X, y, weights.view()),
    )
    with assert_raises(contains="metric failure"):
        _ = make_scorer[Estimator](failure).score(model, X, y, None)
