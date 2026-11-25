"""Dense multilabel metric values, error contracts and weighted CV."""

from std.math import inf, nan
from std.testing import assert_false, assert_true

from moxie.metrics import (
    average_precision_score, average_precision_score_raw, coverage_error, ndcg_score,
    label_ranking_average_precision_score, label_ranking_loss, roc_auc_score,
    roc_auc_score_raw,
)
from moxie.model_selection import (
    DenseSupervisedAdapter, ErrorPolicy, IndexSplit, KFold, TypedScorer,
    cross_val_score,
)
from moxie.multioutput import ClassifierChain
from moxie.naive_bayes import GaussianNB, NumericDomain
from numojo import Item, NDArray, NDArrayStrides, Shape, zeros

comptime Dense = NDArray[DType.float64]
comptime Labels = NDArray[DType.int64]
comptime Classifier = ClassifierChain[GaussianNB[NumericDomain[DType.int64]]]


def _metric[metric: Int, target_dtype: DType, score_dtype: DType](
    y: NDArray[target_dtype], scores: NDArray[score_dtype],
    weights: Optional[Dense] = None,
) raises -> Float64:
    comptime if metric == 0:
        return coverage_error(y, scores, sample_weight=weights)
    elif metric == 1:
        return label_ranking_average_precision_score(y, scores, sample_weight=weights)
    elif metric == 2:
        return label_ranking_loss(y, scores, sample_weight=weights)
    elif metric == 3:
        return average_precision_score(y, scores, sample_weight=weights, average="micro")
    elif metric == 4:
        return roc_auc_score(y, scores, sample_weight=weights, average="weighted")
    else:
        return ndcg_score(y, scores, k=2, sample_weight=weights)


def _print_metrics[target_dtype: DType, score_dtype: DType](
    name: String, y: NDArray[target_dtype], scores: NDArray[score_dtype],
    weights: Optional[Dense] = None,
) raises:
    print(name, _metric[0](y, scores, weights), _metric[1](y, scores, weights),
          _metric[2](y, scores, weights))


def _reject[metric: Int](
    y: Labels, scores: Dense, weights: Optional[Dense] = None,
    *, prefix: String = "ValueError:",
) raises:
    try:
        _ = _metric[metric](y, scores, weights)
    except error:
        assert_true(String(error).startswith(prefix))
        return
    raise Error("invalid multilabel ranking input accepted")


@fieldwise_init
struct RankingScorer[metric: Int](TypedScorer, Copyable):
    comptime Estimator = Classifier
    comptime Input = Dense
    comptime Target = Labels
    comptime Metadata = Optional[Dense]

    def score(
        self, estimator: Classifier, X: Dense, y: Labels, metadata: Self.Metadata,
    ) raises -> Float64:
        return _metric[Self.metric](y, estimator.predict_proba(X), metadata)


def _cross_validation() raises:
    var X = Dense(Shape(12, 1))
    var y = Labels(Shape(12, 3))
    var weights = Dense(Shape(12))
    for row in range(12):
        X[Item(row, 0)] = Float64(row)
        y[Item(row, 0)] = Int64(row % 2)
        y[Item(row, 1)] = Int64((row // 2) % 2)
        y[Item(row, 2)] = Int64(Int(row % 3 == 0))
        weights[Item(row)] = Float64(row + 1)

    var model = Classifier(GaussianNB[NumericDomain[DType.int64]]())
    var splits = List[IndexSplit]()
    var cursor = KFold(3).split(12)
    while True:
        var split = cursor.next()
        if not split:
            break
        splits.append(split.value().copy())

    comptime for metric in range(6):
        comptime Scorer = RankingScorer[metric]
        comptime Adapter = DenseSupervisedAdapter[Classifier, Labels, S=Scorer]
        var scores = cross_val_score[Adapter](
            model, X, y, Adapter(scoring=Scorer()), Scorer(), splits, None,
            weights.view(), error_score=ErrorPolicy(True, 0),
        )
        assert_false(model.__sklearn_is_fitted__())
        print("cv_" + String(metric), scores[Item(0)], scores[Item(1)], scores[Item(2)])


def _print_vector(name: String, scores: Dense) raises:
    print(name, end="")
    for i in range(scores.shape[0]):
        print(" ", scores[Item(i)], sep="", end="")
    print()


def _print_averages[target_dtype: DType, score_dtype: DType](
    name: String, y: NDArray[target_dtype], scores: NDArray[score_dtype],
    weights: Optional[Dense] = None,
) raises:
    var averages: List[String] = ["macro", "weighted", "micro", "samples"]
    for average in averages:
        print(
            name + "_" + average,
            average_precision_score(y, scores, sample_weight=weights, average=average),
            roc_auc_score(y, scores, sample_weight=weights, average=average),
            roc_auc_score(y, scores, sample_weight=weights, average=average, max_fpr=0.4),
        )
    _print_vector(name + "_ap", average_precision_score_raw(y, scores, sample_weight=weights))
    _print_vector(name + "_auc", roc_auc_score_raw(y, scores, sample_weight=weights))
    _print_vector(
        name + "_partial", roc_auc_score_raw(y, scores, sample_weight=weights, max_fpr=0.4),
    )


def _averages() raises:
    var y = Labels(Shape(6, 3))
    var scores = NDArray[DType.float32](Shape(6, 3))
    var dense_weights = Dense(Shape(6))
    var signed_weights = Dense(Shape(6))
    for row in range(6):
        dense_weights[Item(row)] = Float64(row)
        signed_weights[Item(row)] = 1 if row % 2 == 0 else -1
        for column in range(3):
            y[Item(row, column)] = Int64(Int((row + column) % 3 <= row % 2))
            scores[Item(row, column)] = Float32((2 * row + column * column) % 5 - 2)
    _print_averages("averages", y, scores)
    _print_averages("weighted_averages", y, scores, dense_weights.view())
    var wide_y = y.astype[DType.float64]()
    _print_averages(
        "strided_averages",
        wide_y.view_with_layout(Shape(6, 3), NDArrayStrides(-3, -1), 17),
        scores.view_with_layout(Shape(6, 3), NDArrayStrides(-3, -1), 17),
        dense_weights.view_with_layout(Shape(6), NDArrayStrides(-1), 5),
    )
    var binary: List[Int] = [0, 1]
    print("binary_average", average_precision_score(
        binary, zeros[DType.float64](Shape(2)), average="samples",
    ))
    _reject[3](y, scores.astype[DType.float64](), zeros[DType.float64](Shape(6)))
    _reject[4](y, scores.astype[DType.float64](), zeros[DType.float64](Shape(6, 1)))
    try:
        _ = average_precision_score(y, scores, pos_label=Int64(0))
        raise Error("multilabel average precision accepted pos_label=0")
    except error:
        assert_true(String(error).startswith("ValueError:"))
    try:
        _ = roc_auc_score(y, scores, sample_weight=signed_weights.view(), average="samples")
        raise Error("multilabel samples accepted zero-total weights")
    except error:
        assert_true(String(error).startswith("ZeroDivisionError:"))
    try:
        _ = average_precision_score(y, scores, average="invalid")
        raise Error("multilabel average precision accepted invalid average")
    except error:
        assert_true(String(error).startswith("ValueError:"))

    var wide_scores = scores.astype[DType.float64]()
    _reject[3](y, zeros[DType.float64](Shape(6)))
    _reject[4](y, zeros[DType.float64](Shape(6, 2)))
    wide_scores[Item(0, 0)] = nan[DType.float64]()
    _reject[3](y, wide_scores)
    _reject[4](y, wide_scores)
    wide_scores[Item(0, 0)] = Float64(scores[Item(0, 0)])
    y[Item(0, 0)] = 2
    _reject[3](y, wide_scores)
    _reject[4](y, wide_scores)
    y[Item(0, 0)] = 1

    dense_weights[Item(0)] = inf[DType.float64]()
    print(
        "nonfinite_samples",
        average_precision_score(y, scores, average="samples", sample_weight=dense_weights.view()),
        roc_auc_score(y, scores, average="samples", sample_weight=dense_weights.view()),
    )
    _reject[3](y, wide_scores, dense_weights.view())
    _reject[4](y, wide_scores, dense_weights.view())

    var alternate = y.astype[DType.float64]()
    for row in range(6):
        for column in range(3):
            alternate[Item(row, column)] = 2 * alternate[Item(row, column)] - 1
    _print_averages("alternate_averages", alternate, scores)
    for row in range(6):
        y[Item(row, 2)] = 0
    _print_vector("empty_label_ap", average_precision_score_raw(y, scores))
    _print_vector("empty_label_auc", roc_auc_score_raw(y, scores))
    print("empty_label_weighted", roc_auc_score(y, scores, average="weighted"))
    print("empty_label_macro", roc_auc_score(y, scores))
    for row in range(6):
        for column in range(3):
            y[Item(row, column)] = 0
    var zero_weights = zeros[DType.float64](Shape(6))
    print(
        "zero_support",
        average_precision_score(y, scores, average="weighted", sample_weight=zero_weights.view()),
        roc_auc_score(y, scores, average="weighted", sample_weight=zero_weights.view()),
    )


def main() raises:
    var y = Labels(Shape(7, 5))
    var scores = NDArray[DType.float32](Shape(7, 5))
    var weights = Dense(Shape(7))
    for row in range(7):
        weights[Item(row)] = Float64(row - 1)
        for column in range(5):
            y[Item(row, column)] = Int64(
                Int(row == 1 or (row > 1 and (row * 3 + column * 4) % 7 < 3))
            )
            scores[Item(row, column)] = Float32((row + column * column) % 4 - 2)
    _print_metrics("mixed", y, scores)
    _print_metrics("weighted", y, scores, weights.view())
    var wide_scores = scores.astype[DType.float64]()
    for row in range(7):
        var shape = Shape(1, 5)
        var strides = NDArrayStrides(5, 1)
        _print_metrics(
            "row_" + String(row), y.view_with_layout(shape, strides, row * 5),
            wide_scores.view_with_layout(shape, strides, row * 5),
        )
    _print_metrics(
        "strided", y.view_with_layout(Shape(7, 5), NDArrayStrides(-5, -1), 34),
        scores.view_with_layout(Shape(7, 5), NDArrayStrides(-5, -1), 34),
        weights.view_with_layout(Shape(7), NDArrayStrides(-1), 6),
    )

    var all_tied = zeros[DType.float64](Shape(7, 5))
    all_tied[Item(2, 0)] = -0.0
    _print_metrics("all_tied", y, all_tied)
    var other = y.astype[DType.float32]()
    for row in range(7):
        for column in range(5):
            other[Item(row, column)] = -2 * other[Item(row, column)]
    _print_metrics("other_indicators", other, scores)
    var single = zeros[DType.int64](Shape(2, 1))
    var single_scores = zeros[DType.float64](Shape(2, 1))
    single[Item(1, 0)] = -1
    print("single", label_ranking_average_precision_score(single, single_scores))

    var zero = zeros[DType.float64](Shape(7))
    print("zero_lrap", label_ranking_average_precision_score(y, scores, sample_weight=zero.view()))
    zero[Item(0)] = 1
    zero[Item(2)] = -1
    print("cancel_lrap", label_ranking_average_precision_score(y, scores, sample_weight=zero.view()))
    _reject[0](y, all_tied, zero.view(), prefix="ZeroDivisionError:")
    _reject[2](y, all_tied, zero.view(), prefix="ZeroDivisionError:")
    zero[Item(0)] = inf[DType.float64]()
    _print_metrics("nonfinite_weight", y, scores, zero.view())

    _reject[0](single, single_scores)
    _reject[2](single, single_scores)
    comptime for metric in range(3):
        _reject[metric](y, zeros[DType.float64](Shape(7)))
        _reject[metric](y, zeros[DType.float64](Shape(6, 5)))
        _reject[metric](y, zeros[DType.float64](Shape(7, 4)))
        _reject[metric](zeros[DType.int64](Shape(0, 5)), zeros[DType.float64](Shape(0, 5)))
        _reject[metric](zeros[DType.int64](Shape(7, 0)), zeros[DType.float64](Shape(7, 0)))
        _reject[metric](y, all_tied, zeros[DType.float64](Shape(6)))
        _reject[metric](y, all_tied, zeros[DType.float64](Shape(7, 1)))
        all_tied[Item(0, 0)] = nan[DType.float64]()
        _reject[metric](y, all_tied)
        all_tied[Item(0, 0)] = 0
        y[Item(0, 1)] = 2
        _reject[metric](y, all_tied)
        y[Item(0, 1)] = 0
    _averages()
    _cross_validation()
