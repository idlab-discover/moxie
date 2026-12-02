# Ranking semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Discounted cumulative gain for dense relevance and score matrices."""

from std.builtin.sort import sort
from std.math import isfinite, min

from moxie.utils.multiclass import _numeric_dtype
from moxie.metrics._classification import _Weights, _check_rows
from moxie.metrics._ranking import _RankedSample, _check_ranking_weights
from std.math import log
from numojo import Item, NDArray


def _row_gain[target_dtype: DType](
    ranked: List[_RankedSample], discounts: List[Float64],
    y_true: NDArray[target_dtype], row: Int, ignore_ties: Bool,
) raises -> Float64:
    var gain: Float64 = 0
    if ignore_ties:
        for rank in range(len(discounts)):
            gain += Float64(y_true[Item(row, -ranked[rank].row)]) * discounts[rank]
        return gain

    var start = 0
    while start < len(discounts):
        var end = start
        var relevance: Float64 = 0
        var discount: Float64 = 0
        var score = ranked[start].score
        # The mean includes every tied document, even those below the cutoff.
        while end < len(ranked) and ranked[end].score == score:
            relevance += Float64(y_true[Item(row, ranked[end].row)])
            if end < len(discounts):
                discount += discounts[end]
            end += 1
        gain += (relevance / Float64(end - start)) * discount
        start = end
    return gain


def _discounted_gain[normalize: Bool, target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype],
    k: Optional[Int], log_base: Float64, sample_weight: _Weights, ignore_ties: Bool,
) raises -> Float64:
    _numeric_dtype[target_dtype]()
    comptime assert score_dtype in (DType.float32, DType.float64), (
        "ranking scores require Float32 or Float64"
    )
    if y_true.ndim != 2 or y_score.ndim != 2:
        raise Error("ValueError: discounted gain requires rank-two targets and scores")
    var rows = y_true.shape[0]
    var columns = y_true.shape[1]
    _check_rows(rows, y_score.shape[0])
    if columns < 2 or columns != y_score.shape[1]:
        raise Error("ValueError: targets and scores must have the same two or more columns")
    if k and k.value() < 1:
        raise Error("ValueError: k must be positive")
    if not isfinite(log_base) or log_base <= 0:
        raise Error("ValueError: log_base must be finite and positive")
    _check_ranking_weights(sample_weight, rows, finite=False)

    var limit = min(k.or_else(columns), columns)
    var log_scale = log(log_base)
    var discounts = List[Float64](capacity=limit)
    for rank in range(limit):
        discounts.append(log_scale / log(Float64(rank) + 2))

    var ranked = List[_RankedSample](length=columns, fill=_RankedSample(0, 0))
    var total: Float64 = 0
    var weight_total: Float64 = 0
    for row in range(rows):
        for column in range(columns):
            var relevance = Float64(y_true[Item(row, column)])
            var score = Float64(y_score[Item(row, column)])
            if not isfinite(relevance) or not isfinite(score):
                raise Error("ValueError: targets and scores must be finite")
            comptime if normalize:
                if relevance < 0:
                    raise Error("ValueError: ndcg_score requires nonnegative relevance")
            # Negated indices make equal scores favor the later column.
            ranked[column] = _RankedSample(score, -column if ignore_ties else column)
        sort(ranked)
        var gain = _row_gain(ranked, discounts, y_true, row, ignore_ties)
        comptime if normalize:
            for column in range(columns):
                ranked[column] = _RankedSample(Float64(y_true[Item(row, column)]), -column)
            sort(ranked)
            var ideal = _row_gain(ranked, discounts, y_true, row, True)
            gain = 0 if ideal == 0 else gain / ideal
        var weight = sample_weight.value()[Item(row)] if sample_weight else Float64(1)
        total += weight * gain
        weight_total += weight

    if weight_total == 0:
        raise Error("ZeroDivisionError: sample weights sum to zero")
    return total / weight_total


def dcg_score[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype], *,
    k: Optional[Int] = None, log_base: Float64 = 2,
    sample_weight: _Weights = None, ignore_ties: Bool = False,
) raises -> Float64:
    """Average discounted relevance at the highest predicted ranks."""
    return _discounted_gain[False](y_true, y_score, k, log_base, sample_weight, ignore_ties)


def ndcg_score[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype], *,
    k: Optional[Int] = None, sample_weight: _Weights = None, ignore_ties: Bool = False,
) raises -> Float64:
    """Average per-row DCG divided by the ideal DCG at the same cutoff."""
    return _discounted_gain[True](y_true, y_score, k, 2, sample_weight, ignore_ties)
