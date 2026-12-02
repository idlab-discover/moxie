# Ranking semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Sample-wise ranking metrics for dense multilabel indicators."""

from std.builtin.sort import sort
from std.math import inf, isfinite, min

from moxie.utils.multiclass import _numeric_dtype, type_of_target
from moxie.metrics._classification import _Weights, _check_rows
from moxie.metrics._ranking import _RankedSample
from numojo import Item, NDArray


def _ranked_row[target_dtype: DType, precision: Bool](
    ranked: List[_RankedSample], y_true: NDArray[target_dtype], row: Int,
    positives: Int,
) raises -> Float64:
    var columns = len(ranked)
    if positives == 0 or positives == columns:
        return 1 if precision else 0

    var total: Float64 = 0
    var positives_seen = 0
    var start = 0
    while start < columns:
        var end = start
        var tied_positives = 0
        var score = ranked[start].score
        while end < columns and ranked[end].score == score:
            tied_positives += Int(y_true[Item(row, ranked[end].row)] != 0)
            end += 1
        positives_seen += tied_positives
        comptime if precision:
            total += Float64(tied_positives) * (Float64(positives_seen) / Float64(end))
        else:
            # A positive is misranked against every negative in or above its group.
            total += Float64(tied_positives) * Float64(end - positives_seen)
        start = end

    comptime if precision:
        return total / Float64(positives)
    else:
        return total / (Float64(positives) * Float64(columns - positives))


def _multilabel_score[coverage: Bool, precision: Bool, target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype], sample_weight: _Weights,
) raises -> Float64:
    _numeric_dtype[target_dtype]()
    comptime assert score_dtype in (DType.float32, DType.float64), (
        "ranking scores require Float32 or Float64"
    )
    if y_true.ndim != 2 or y_score.ndim != 2:
        raise Error("ValueError: multilabel ranking requires rank-two targets and scores")
    var rows = y_true.shape[0]
    var columns = y_true.shape[1]
    _check_rows(rows, y_score.shape[0])
    if columns != y_score.shape[1] or columns < (1 if precision else 2):
        raise Error("ValueError: incompatible multilabel ranking columns")
    if sample_weight:
        ref weights = sample_weight.value()
        if weights.ndim != 1 or weights.shape[0] != rows:
            raise Error("ValueError: sample_weight must be a vector with one value per sample")

    var ranked = List[_RankedSample](capacity=0 if coverage else columns)
    var total: Float64 = 0
    var weight_total: Float64 = 0
    var ordinary_indicators = True
    for row in range(rows):
        var positives = 0
        var lowest_relevant = inf[DType.float64]()
        for column in range(columns):
            var index = Item(row, column)
            var target = y_true[index]
            var score = Float64(y_score[index])
            if not isfinite(score):
                raise Error("ValueError: y_score must be finite")
            ordinary_indicators = ordinary_indicators and (target == 0 or target == 1)
            if target != 0:
                positives += 1
                comptime if coverage:
                    lowest_relevant = min(lowest_relevant, score)
            comptime if not coverage:
                ranked.append(_RankedSample(score, column))

        var value: Float64 = 0
        comptime if coverage:
            if positives > 0:
                for column in range(columns):
                    var score = Float64(y_score[Item(row, column)])
                    value += Float64(score >= lowest_relevant)
        else:
            if positives > 0 and positives < columns:
                sort(Span(ranked))
            value = _ranked_row[target_dtype, precision](ranked, y_true, row, positives)
            ranked.clear()

        var weight = sample_weight.value()[Item(row)] if sample_weight else Float64(1)
        total += weight * value
        weight_total += weight

    if not ordinary_indicators:
        var target_kind = type_of_target(y_true)
        if target_kind != "multilabel-indicator" and not (precision and target_kind == "binary"):
            raise Error("ValueError: expected multilabel indicator targets")
    if not precision and weight_total == 0:
        raise Error("ZeroDivisionError: sample weights sum to zero")
    return total / weight_total


def coverage_error[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype],
    *, sample_weight: _Weights = None,
) raises -> Float64:
    """Average the maximal rank needed to cover all relevant labels in a sample."""
    return _multilabel_score[True, False](y_true, y_score, sample_weight)


def label_ranking_average_precision_score[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype],
    *, sample_weight: _Weights = None,
) raises -> Float64:
    """Average precision at the maximal tied rank of each relevant label."""
    return _multilabel_score[False, True](y_true, y_score, sample_weight)


def label_ranking_loss[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype],
    *, sample_weight: _Weights = None,
) raises -> Float64:
    """Average the fraction of relevant/irrelevant pairs tied or misordered."""
    return _multilabel_score[False, False](y_true, y_score, sample_weight)
