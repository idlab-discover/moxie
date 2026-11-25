"""Native value and error probes for dense discounted gain."""

from std.math import inf, nan
from std.testing import assert_true

from moxie.metrics import dcg_score, ndcg_score
from numojo import Item, NDArray, NDArrayStrides, Shape, zeros

comptime Dense = NDArray[DType.float64]


def _scores[target_dtype: DType, score_dtype: DType](
    name: String, y: NDArray[target_dtype], scores: NDArray[score_dtype],
    weights: Optional[Dense] = None, *, ignore_ties: Bool = False,
) raises:
    print(
        name,
        dcg_score(y, scores, sample_weight=weights, ignore_ties=ignore_ties),
        dcg_score(y, scores, k=1, sample_weight=weights, ignore_ties=ignore_ties),
        dcg_score(y, scores, k=2, log_base=10, sample_weight=weights, ignore_ties=ignore_ties),
        ndcg_score(y, scores, sample_weight=weights, ignore_ties=ignore_ties),
        ndcg_score(y, scores, k=1, sample_weight=weights, ignore_ties=ignore_ties),
        ndcg_score(y, scores, k=20, sample_weight=weights, ignore_ties=ignore_ties),
    )


def _reject[normalize: Bool](
    y: Dense, score: Dense, weights: Optional[Dense] = None,
    *, k: Optional[Int] = None, log_base: Float64 = 2, prefix: String = "ValueError:",
) raises:
    try:
        comptime if normalize:
            _ = ndcg_score(y, score, k=k, sample_weight=weights)
        else:
            _ = dcg_score(y, score, k=k, log_base=log_base, sample_weight=weights)
    except error:
        assert_true(String(error).startswith(prefix))
        return
    raise Error("invalid discounted gain input accepted")


def main() raises:
    var y = Dense(Shape(5, 6))
    var score = NDArray[DType.float32](Shape(5, 6))
    var weights = Dense(Shape(5))
    var unique = Dense(Shape(5, 6))
    for row in range(5):
        weights[Item(row)] = Float64(row - 1)
        for column in range(6):
            y[Item(row, column)] = Float64((row * column + 3 * column) % 7) / 2 if row else 0
            score[Item(row, column)] = Float32((row + column * column) % 5)
            unique[Item(row, column)] = Float64((column + row) % 6)

    _scores("tied", y, score)
    _scores("weighted", y, score, weights.view())
    _scores(
        "strided", y.view_with_layout(Shape(5, 6), NDArrayStrides(-6, -1), 29),
        score.view_with_layout(Shape(5, 6), NDArrayStrides(-6, -1), 29),
        weights.view_with_layout(Shape(5), NDArrayStrides(-1), 4),
    )
    _scores("unique", y.astype[DType.float32](), unique, ignore_ties=True)
    _scores("integer_relevance", y.astype[DType.int64](), score)
    _scores("ideal", y, y)
    var tied = zeros[DType.float64](Shape(5, 6))
    tied[Item(0, 2)] = -0.0
    _scores("all_tied", y, tied)
    _scores("zero_relevance", tied, score)

    var one = Dense(Shape(1, 5))
    one[Item(0, 0)] = 10
    one[Item(0, 1)] = 0
    one[Item(0, 2)] = 0
    one[Item(0, 3)] = 1
    one[Item(0, 4)] = 5
    var example = zeros[DType.float64](Shape(1, 5))
    example[Item(0, 0)] = 1
    example[Item(0, 4)] = 1
    _scores("documented_ties", one, example)
    print("assume_unique", dcg_score(one, example, k=1, ignore_ties=True),
          ndcg_score(one, example, k=1, ignore_ties=True))

    var wide_scores = score.astype[DType.float64]()
    y[Item(0, 0)] = -3
    print("signed_relevance", dcg_score(y, score), dcg_score(y, score, log_base=0.5),
          dcg_score(y, score, log_base=1))
    _reject[True](y, wide_scores)
    y[Item(0, 0)] = 0
    var zero_weights = zeros[DType.float64](Shape(5))
    var single_column = zeros[DType.float64](Shape(5, 1))
    var empty_rows = zeros[DType.float64](Shape(0, 6))
    comptime for mode in range(2):
        comptime normalize = mode == 1
        _reject[normalize](y, wide_scores, k=0)
        _reject[normalize](y, wide_scores, zero_weights.view(), prefix="ZeroDivisionError:")
        _reject[normalize](y, wide_scores, zeros[DType.float64](Shape(4)))
        _reject[normalize](y, wide_scores, zeros[DType.float64](Shape(5, 1)))
        _reject[normalize](y, zeros[DType.float64](Shape(5)))
        _reject[normalize](y, zeros[DType.float64](Shape(4, 6)))
        _reject[normalize](single_column, single_column)
        _reject[normalize](empty_rows, empty_rows)
        wide_scores[Item(0, 0)] = nan[DType.float64]()
        _reject[normalize](y, wide_scores)
        wide_scores[Item(0, 0)] = Float64(score[Item(0, 0)])
        y[Item(0, 0)] = inf[DType.float64]()
        _reject[normalize](y, wide_scores)
        y[Item(0, 0)] = 0

    _reject[False](y, wide_scores, log_base=-1)
    _reject[False](y, wide_scores, log_base=inf[DType.float64]())
    _reject[True](y, zeros[DType.float64](Shape(5, 7)))
    _reject[False](y, zeros[DType.float64](Shape(5, 7)))
    zero_weights[Item(0)] = inf[DType.float64]()
    print("nonfinite_weights", dcg_score(y, score, sample_weight=zero_weights.view()),
          ndcg_score(y, score, sample_weight=zero_weights.view()))
