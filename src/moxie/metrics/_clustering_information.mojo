# Score semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Information measures for dense cluster labels and contingency counts."""

from std.math import isfinite, sqrt

from moxie.metrics._clustering import (
    _Partition,
    _check_partition_lengths,
    _cluster_index,
)
from numax.core.compensated import Compensated
from numax.core.libm import log
from numojo import Item, NDArray, Shape, zeros

comptime _Sum = Compensated[DType.float64, 1]


@fieldwise_init
struct _Marginals(Movable):
    var rows: NDArray[DType.int64]
    var columns: NDArray[DType.int64]
    var samples: Int64


def _matrix_marginals(matrix: NDArray[DType.int64]) raises -> _Marginals:
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise Error("ValueError: contingency must be a nonempty rank-two matrix")
    var rows = zeros[DType.int64](Shape(matrix.shape[0]))
    var columns = zeros[DType.int64](Shape(matrix.shape[1]))
    var total: Int64 = 0
    for row in range(rows.size):
        for column in range(columns.size):
            var count = matrix[Item(row, column)]
            if count < 0 or count > Int64.MAX - total:
                raise Error(
                    "ValueError: contingency requires nonnegative counts with an Int64 total"
                )
            total += count
            rows[Item(row)] = rows[Item(row)] + count
            columns[Item(column)] = columns[Item(column)] + count
    return _Marginals(rows^, columns^, total)


def _information_term(
    count: Int64, row: Int64, column: Int64, samples: Int64
) -> Float64:
    if count == 0:
        return 0.0
    var joint = UInt128(count) * UInt128(samples)
    var marginal = UInt128(row) * UInt128(column)
    return Float64(count) / Float64(samples) * log(Float64(joint) / Float64(marginal))


def _observed_information(truth: _Partition, prediction: _Partition) raises -> Float64:
    _check_partition_lengths(truth, prediction)
    if truth.counts.size <= 1 or prediction.counts.size <= 1:
        return 0.0
    var width = UInt64(prediction.counts.size)
    if UInt64(truth.counts.size) > UInt64.MAX // width:
        raise Error("ValueError: joint cluster indices exceed UInt64")
    var cells = Dict[UInt64, Int64]()
    var samples = truth.inverse.size
    for sample in range(samples):
        var row = UInt64(truth.inverse[Item(sample)])
        var column = UInt64(prediction.inverse[Item(sample)])
        var key = row * width + column
        cells[key] = cells.get(key, 0) + 1

    var information = _Sum(0.0, 0.0)
    for entry in cells.items():
        var term = _information_term(
            entry.value,
            truth.counts[Item(Int(entry.key // width))],
            prediction.counts[Item(Int(entry.key % width))],
            Int64(samples),
        )
        information = information + _Sum(term, 0.0)
    return max(0.0, information.value)


def mutual_info_score(
    labels_true: Some[Movable], labels_pred: Some[Movable]
) raises -> Float64:
    """Measure the mutual information in nats between two cluster assignments."""
    var truth = _cluster_index(labels_true)
    var prediction = _cluster_index(labels_pred)
    if truth.inverse.size == 0 and prediction.inverse.size == 0:
        raise Error("ValueError: mutual information requires at least one label")
    return _observed_information(truth, prediction)


def mutual_info_score(*, contingency: NDArray[DType.int64]) raises -> Float64:
    """Measure mutual information in nats from a precomputed dense contingency."""
    var margins = _matrix_marginals(contingency)
    if margins.rows.size == 1 or margins.columns.size == 1:
        return 0.0
    if margins.samples == 0:
        raise Error("ValueError: mutual information requires a positive contingency total")
    var information = _Sum(0.0, 0.0)
    for row in range(margins.rows.size):
        for column in range(margins.columns.size):
            var term = _information_term(
                contingency[Item(row, column)],
                margins.rows[Item(row)],
                margins.columns[Item(column)],
                margins.samples,
            )
            information = information + _Sum(term, 0.0)
    return max(0.0, information.value)


def _entropy(counts: NDArray[DType.int64], samples: Int) raises -> Float64:
    if samples == 0:
        return 1.0
    var total = _Sum(0.0, 0.0)
    for index in range(counts.size):
        var probability = Float64(counts[Item(index)]) / Float64(samples)
        total = total + _Sum(-probability * log(probability), 0.0)
    return total.value


def entropy(labels: Some[Movable]) raises -> Float64:
    """Return the entropy in nats of a partition, or one for empty input."""
    var partition = _cluster_index(labels)
    return _entropy(partition.counts, partition.inverse.size)


def _normalizer(method: String, truth: Float64, prediction: Float64) -> Float64:
    if method == "min":
        return min(truth, prediction)
    if method == "max":
        return max(truth, prediction)
    if method == "geometric":
        return sqrt(truth * prediction)
    return (truth + prediction) * 0.5


def _validate_average(method: String) raises:
    if (
        method != "min" and method != "max"
        and method != "geometric" and method != "arithmetic"
    ):
        raise Error("ValueError: average_method must be min, max, geometric, or arithmetic")


def normalized_mutual_info_score(
    labels_true: Some[Movable],
    labels_pred: Some[Movable],
    *,
    average_method: String = "arithmetic",
) raises -> Float64:
    """Normalize mutual information by a selected mean of the marginal entropies."""
    _validate_average(average_method)
    var truth = _cluster_index(labels_true)
    var prediction = _cluster_index(labels_pred)
    var information = _observed_information(truth, prediction)
    if truth.counts.size <= 1 and prediction.counts.size <= 1:
        return 1.0
    if information == 0.0:
        return 0.0
    var samples = truth.inverse.size
    return information / _normalizer(
        average_method, _entropy(truth.counts, samples), _entropy(prediction.counts, samples)
    )


def _homogeneity_completeness(
    labels_true: Some[Movable], labels_pred: Some[Movable]
) raises -> Tuple[Float64, Float64]:
    var truth = _cluster_index(labels_true)
    var prediction = _cluster_index(labels_pred)
    var information = _observed_information(truth, prediction)
    if truth.inverse.size == 0:
        return (1.0, 1.0)
    var truth_entropy = _entropy(truth.counts, truth.inverse.size)
    var prediction_entropy = _entropy(prediction.counts, prediction.inverse.size)
    return (
        information / truth_entropy if truth_entropy > 0.0 else 1.0,
        information / prediction_entropy if prediction_entropy > 0.0 else 1.0,
    )


def homogeneity_score(
    labels_true: Some[Movable], labels_pred: Some[Movable]
) raises -> Float64:
    """Return mutual information normalized by the entropy of the true labels."""
    return _homogeneity_completeness(labels_true, labels_pred)[0]


def completeness_score(
    labels_true: Some[Movable], labels_pred: Some[Movable]
) raises -> Float64:
    """Return mutual information normalized by the entropy of the predicted labels."""
    return _homogeneity_completeness(labels_true, labels_pred)[1]


def homogeneity_completeness_v_measure(
    labels_true: Some[Movable],
    labels_pred: Some[Movable],
    *,
    beta: Float64 = 1.0,
) raises -> Tuple[Float64, Float64, Float64]:
    """Return homogeneity, completeness, and their weighted harmonic mean."""
    if not isfinite(beta) or beta < 0.0:
        raise Error("ValueError: beta must be finite and nonnegative")
    var homogeneity, completeness = _homogeneity_completeness(labels_true, labels_pred)
    if homogeneity + completeness == 0.0:
        return (homogeneity, completeness, 0.0)
    var scale = max(1.0, beta)
    var scaled_beta = beta / scale
    var denominator = scaled_beta * homogeneity + completeness / scale
    if denominator == 0.0:
        raise Error("ZeroDivisionError: V-measure is undefined for these labels at beta=0")
    var measure = (1.0 / scale + scaled_beta) * homogeneity * completeness / denominator
    return (homogeneity, completeness, measure)


def v_measure_score(
    labels_true: Some[Movable],
    labels_pred: Some[Movable],
    *,
    beta: Float64 = 1.0,
) raises -> Float64:
    """Return the weighted harmonic mean of homogeneity and completeness."""
    return homogeneity_completeness_v_measure(labels_true, labels_pred, beta=beta)[2]


def _size_frequencies(counts: NDArray[DType.int64]) raises -> Dict[Int64, Int64]:
    var frequencies = Dict[Int64, Int64]()
    for index in range(counts.size):
        var count = counts[Item(index)]
        if count > 0:
            frequencies[count] = frequencies.get(count, 0) + 1
    return frequencies^


def _expected_cell(row: Int64, column: Int64, samples: Int64) -> Float64:
    # Adjacent hypergeometric mass ratios, starting at a mode with relative mass 1.
    var lower = max(Int64(0), row - (samples - column))
    var upper = min(row, column)
    var mode = Int64(
        ((UInt128(row) + 1) * (UInt128(column) + 1)) // (UInt128(samples) + 2)
    )
    # The mass of all omitted terms is bounded by samples times this cutoff.
    var cutoff = 1e-30 / Float64(samples)
    var mass: Float64 = 1.0
    var weight: Float64 = 1.0
    var information = _Sum(_information_term(mode, row, column, samples), 0.0)
    var overlap = mode
    while overlap > lower:
        var remainder = (samples - row) - (column - overlap)
        weight *= (Float64(overlap) * Float64(remainder)) / (
            Float64(row - overlap + 1) * Float64(column - overlap + 1)
        )
        overlap -= 1
        if weight < cutoff:
            break
        mass += weight
        var term = weight * _information_term(overlap, row, column, samples)
        information = information + _Sum(term, 0.0)
    overlap = mode
    weight = 1.0
    while overlap < upper:
        var remainder = (samples - row) - (column - overlap)
        weight *= (Float64(row - overlap) * Float64(column - overlap)) / (
            Float64(overlap + 1) * Float64(remainder + 1)
        )
        overlap += 1
        if weight < cutoff:
            break
        mass += weight
        var term = weight * _information_term(overlap, row, column, samples)
        information = information + _Sum(term, 0.0)
    return information.value / mass


def _expected_information(
    rows: NDArray[DType.int64], columns: NDArray[DType.int64], samples: Int64
) raises -> Float64:
    var row_sizes = _size_frequencies(rows)
    var column_sizes = _size_frequencies(columns)
    var information = _Sum(0.0, 0.0)
    for row in row_sizes.items():
        if row.key == samples:
            return 0.0
        for column in column_sizes.items():
            if column.key == samples:
                return 0.0
            var term = (
                Float64(row.value) * Float64(column.value)
                * _expected_cell(row.key, column.key, samples)
            )
            information = information + _Sum(term, 0.0)
    return max(0.0, information.value)


def expected_mutual_information(
    contingency: NDArray[DType.int64], n_samples: Int
) raises -> Float64:
    """Return mutual information expected by chance with fixed cluster sizes."""
    var margins = _matrix_marginals(contingency)
    if Int64(n_samples) != margins.samples:
        raise Error("ValueError: n_samples must equal the total contingency count")
    return _expected_information(margins.rows, margins.columns, margins.samples)


def _signed_epsilon_floor(value: Float64) -> Float64:
    comptime epsilon = Float64(2.220446049250313e-16)
    return min(value, -epsilon) if value < 0.0 else max(value, epsilon)


def adjusted_mutual_info_score(
    labels_true: Some[Movable],
    labels_pred: Some[Movable],
    *,
    average_method: String = "arithmetic",
) raises -> Float64:
    """Normalize mutual information after subtracting its fixed-marginal expectation."""
    _validate_average(average_method)
    var truth = _cluster_index(labels_true)
    var prediction = _cluster_index(labels_pred)
    _check_partition_lengths(truth, prediction)
    if truth.counts.size <= 1 or prediction.counts.size <= 1:
        return 1.0 if truth.counts.size == prediction.counts.size else 0.0

    var samples = truth.inverse.size
    # Singleton partitions fix the MI at the coarser partition's entropy.
    if truth.counts.size == samples or prediction.counts.size == samples:
        var zero_denominator = (
            average_method == "min" or truth.counts.size == prediction.counts.size
        )
        return 1.0 if zero_denominator else 0.0

    var information = _observed_information(truth, prediction)
    var expected = _expected_information(truth.counts, prediction.counts, Int64(samples))
    var normalizer = _normalizer(
        average_method, _entropy(truth.counts, samples), _entropy(prediction.counts, samples)
    )
    return _signed_epsilon_floor(information - expected) / _signed_epsilon_floor(
        normalizer - expected
    )
