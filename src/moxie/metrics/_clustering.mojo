# Clustering semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Contingency matrices and pair-counting scores for dense cluster labels."""

from std.math import isnan, sqrt

from moxie.utils.multiclass import StringTarget, encode_column
from numojo import Item, NDArray, Shape, zeros
from moxie.utils.validation import check_consistent_length


@fieldwise_init
struct _Partition(Movable):
    var inverse: NDArray[DType.int64]
    var counts: NDArray[DType.int64]


def _numeric_cluster_index[dtype: DType](labels: NDArray[dtype]) raises -> _Partition:
    if labels.ndim != 1:
        raise Error("ValueError: cluster labels must be rank one")
    var encoding = encode_column(labels, classification=False)
    return _Partition(encoding.index.inverse.view(), encoding.index.counts.view())


def _string_cluster_index(labels: StringTarget) raises -> _Partition:
    if labels.rank() != 1:
        raise Error("ValueError: cluster labels must be rank one")
    var encoding = encode_column(labels, classification=False)
    return _Partition(encoding.index.inverse.view(), encoding.index.counts.view())


def _cluster_index[Labels: Movable](labels: Labels) raises -> _Partition:
    comptime match Labels:
        case == StringTarget:
            return _string_cluster_index(rebind[StringTarget](labels))
        case == List[String]:
            return _string_cluster_index(StringTarget(rebind[List[String]](labels)))
        case == List[Int]:
            ref integers = rebind[List[Int]](labels)
            var values = zeros[DType.int64](Shape(len(integers)))
            for row in range(len(integers)):
                values[Item(row)] = Int64(integers[row])
            return _numeric_cluster_index(values)
        case == NDArray[DType.int32]:
            return _numeric_cluster_index(rebind[NDArray[DType.int32]](labels))
        case == NDArray[DType.int64]:
            return _numeric_cluster_index(rebind[NDArray[DType.int64]](labels))
        case == NDArray[DType.float32]:
            return _numeric_cluster_index(rebind[NDArray[DType.float32]](labels))
        case == NDArray[DType.float64]:
            return _numeric_cluster_index(rebind[NDArray[DType.float64]](labels))
        case _:
            comptime assert False, "expected a numeric NDArray, StringTarget, List[Int], or List[String]"


def _check_partition_lengths(truth: _Partition, prediction: _Partition) raises:
    check_consistent_length(truth.inverse.size, prediction.inverse.size)


def _contingency(truth: _Partition, prediction: _Partition) raises -> NDArray[DType.int64]:
    _check_partition_lengths(truth, prediction)
    var classes = truth.counts.size
    var clusters = prediction.counts.size
    if clusters > 0 and classes > Int.MAX // 8 // clusters:
        raise Error("ValueError: contingency matrix dimensions overflow")
    var counts = zeros[DType.int64](Shape(classes, clusters))
    for row in range(truth.inverse.size):
        var cell = Item(Int(truth.inverse[Item(row)]), Int(prediction.inverse[Item(row)]))
        counts[cell] = counts[cell] + 1
    return counts^


def contingency_matrix(
    labels_true: Some[Movable],
    labels_pred: Some[Movable],
) raises -> NDArray[DType.int64]:
    """Count joint assignments in independently sorted true and predicted label order."""
    return _contingency(_cluster_index(labels_true), _cluster_index(labels_pred))


def contingency_matrix(
    labels_true: Some[Movable],
    labels_pred: Some[Movable],
    *,
    eps: Float64,
) raises -> NDArray[DType.float64]:
    """Count joint assignments and add eps to every cell, including empty cells."""
    if isnan(eps) or eps < 0:
        raise Error("ValueError: eps must be nonnegative")
    var counts = contingency_matrix(labels_true, labels_pred)
    var result = zeros[DType.float64](counts.shape)
    for row in range(counts.shape[0]):
        for column in range(counts.shape[1]):
            var cell = Item(row, column)
            result[cell] = Float64(counts[cell]) + eps
    return result^


@fieldwise_init
struct _PairCounts:
    var true_negative: Int64
    var false_positive: Int64
    var false_negative: Int64
    var true_positive: Int64


def _same_label_pairs(counts: NDArray[DType.int64]) raises -> Int64:
    var total: Int64 = 0
    for row in range(counts.size):
        var count = counts[Item(row)]
        total += count * (count - 1)
    return total


def _pair_counts(truth: _Partition, prediction: _Partition) raises -> _PairCounts:
    _check_partition_lengths(truth, prediction)
    var samples = Int64(truth.inverse.size)
    if samples > 1 and samples > Int64.MAX // (samples - 1):
        raise Error("ValueError: ordered pair counts exceed Int64")
    var cluster_count = UInt64(prediction.counts.size)
    var cells = Dict[UInt64, Int64]()
    var true_positive: Int64 = 0
    for row in range(truth.inverse.size):
        var key = UInt64(truth.inverse[Item(row)]) * cluster_count + UInt64(
            prediction.inverse[Item(row)]
        )
        var previous = cells.get(key, 0)
        # The new sample forms two ordered pairs with every previous cell member.
        true_positive += 2 * previous
        cells[key] = previous + 1
    var false_negative = _same_label_pairs(truth.counts) - true_positive
    var false_positive = _same_label_pairs(prediction.counts) - true_positive
    var total_pairs = samples * (samples - 1)
    var true_negative = total_pairs - true_positive - false_negative - false_positive
    return _PairCounts(true_negative, false_positive, false_negative, true_positive)


def pair_confusion_matrix(
    labels_true: Some[Movable],
    labels_pred: Some[Movable],
) raises -> NDArray[DType.int64]:
    """Tabulate ordered distinct sample pairs by whether each partition joins them."""
    var counts = _pair_counts(_cluster_index(labels_true), _cluster_index(labels_pred))
    var result = zeros[DType.int64](Shape(2, 2))
    result[Item(0, 0)] = counts.true_negative
    result[Item(0, 1)] = counts.false_positive
    result[Item(1, 0)] = counts.false_negative
    result[Item(1, 1)] = counts.true_positive
    return result^


def rand_score(labels_true: Some[Movable], labels_pred: Some[Movable]) raises -> Float64:
    """Return the fraction of sample pairs with matching join decisions."""
    var counts = _pair_counts(_cluster_index(labels_true), _cluster_index(labels_pred))
    var agreements = counts.true_positive + counts.true_negative
    var disagreements = counts.false_positive + counts.false_negative
    if disagreements == 0:
        return 1.0
    return Float64(agreements) / Float64(agreements + disagreements)


def adjusted_rand_score(
    labels_true: Some[Movable],
    labels_pred: Some[Movable],
) raises -> Float64:
    """Return the Rand index adjusted for chance."""
    var counts = _pair_counts(_cluster_index(labels_true), _cluster_index(labels_pred))
    if counts.false_positive == 0 and counts.false_negative == 0:
        return 1.0
    # Multiply exactly before subtraction to retain small departures from chance.
    var true_negative = UInt128(counts.true_negative)
    var false_positive = UInt128(counts.false_positive)
    var false_negative = UInt128(counts.false_negative)
    var true_positive = UInt128(counts.true_positive)
    var agree_product = true_positive * true_negative
    var disagree_product = false_negative * false_positive
    var nonnegative = agree_product >= disagree_product
    var magnitude = (
        agree_product - disagree_product
        if nonnegative
        else disagree_product - agree_product
    )
    var denominator = (
        (true_positive + false_negative) * (false_negative + true_negative)
        + (true_positive + false_positive) * (false_positive + true_negative)
    )
    var score = 2.0 * Float64(magnitude) / Float64(denominator)
    return score if nonnegative else -score


def fowlkes_mallows_score(
    labels_true: Some[Movable],
    labels_pred: Some[Movable],
) raises -> Float64:
    """Return the geometric mean of pairwise precision and recall."""
    var counts = _pair_counts(_cluster_index(labels_true), _cluster_index(labels_pred))
    if counts.true_positive == 0:
        return 0.0
    var tp = Float64(counts.true_positive)
    return sqrt(tp / Float64(counts.true_positive + counts.false_positive)) * sqrt(
        tp / Float64(counts.true_positive + counts.false_negative)
    )
