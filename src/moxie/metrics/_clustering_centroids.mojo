# Clustering semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Calinski–Harabasz and Davies–Bouldin scores for dense feature matrices."""

from std.math import inf, isfinite, isnan, sqrt

from moxie.metrics._clustering import _Partition, _cluster_index
from numojo import Item, NDArray, Shape, zeros
from moxie.utils.validation import check_consistent_length


def _centroids[dtype: DType](
    X: NDArray[dtype], partition: _Partition
) raises -> NDArray[DType.float64]:
    comptime assert (
        dtype == DType.float32 or dtype == DType.float64 or dtype.is_integral()
    ), "expected a Float32, Float64, or integer feature array"
    if X.ndim != 2 or X.shape[1] == 0:
        raise Error(
            "ValueError: X must be a rank-two matrix with at least one feature"
        )
    var samples = X.shape[0]
    var features = X.shape[1]
    var clusters = partition.counts.size
    check_consistent_length(samples, partition.inverse.size)
    if clusters < 2 or clusters >= samples:
        raise Error("ValueError: expected between 2 and n_samples - 1 clusters")
    if clusters > Int.MAX // 8 // features:
        raise Error("ValueError: centroid matrix dimensions overflow")

    var means = zeros[DType.float64](Shape(clusters, features))
    for row in range(samples):
        var cluster = Int(partition.inverse[Item(row)])
        for feature in range(features):
            var value = Float64(X[Item(row, feature)])
            if not isfinite(value):
                raise Error("ValueError: X must contain only finite values")
            var cell = Item(cluster, feature)
            means[cell] = means[cell] + value
    for cluster in range(clusters):
        var count = Float64(partition.counts[Item(cluster)])
        for feature in range(features):
            var cell = Item(cluster, feature)
            means[cell] = means[cell] / count
    return means^


def _squared_row_distance[dtype: DType](
    X: NDArray[dtype], row: Int, means: NDArray[DType.float64], cluster: Int
) raises -> Float64:
    var squared: Float64 = 0.0
    for feature in range(means.shape[1]):
        var delta = Float64(X[Item(row, feature)]) - means[Item(cluster, feature)]
        squared += delta * delta
    return squared


def calinski_harabasz_score[dtype: DType](
    X: NDArray[dtype], labels: Some[Movable]
) raises -> Float64:
    """Return the degrees-of-freedom-adjusted ratio of between to within dispersion."""
    var partition = _cluster_index(labels)
    var means = _centroids(X, partition)
    var samples = X.shape[0]
    var clusters = means.shape[0]
    var within: Float64 = 0.0
    for row in range(samples):
        var cluster = Int(partition.inverse[Item(row)])
        within += _squared_row_distance(X, row, means, cluster)
    if within == 0.0:
        return 1.0

    var between: Float64 = 0.0
    for feature in range(X.shape[1]):
        var total: Float64 = 0.0
        for row in range(samples):
            total += Float64(X[Item(row, feature)])
        var mean = total / Float64(samples)
        for cluster in range(clusters):
            var delta = means[Item(cluster, feature)] - mean
            between += Float64(partition.counts[Item(cluster)]) * (delta * delta)
    return between * Float64(samples - clusters) / (within * Float64(clusters - 1))


def davies_bouldin_score[dtype: DType](
    X: NDArray[dtype], labels: Some[Movable]
) raises -> Float64:
    """Return the mean of each cluster's worst relative scatter."""
    var partition = _cluster_index(labels)
    var means = _centroids(X, partition)
    var clusters = means.shape[0]
    var scatter = List[Float64](length=clusters, fill=0.0)
    for row in range(X.shape[0]):
        var cluster = Int(partition.inverse[Item(row)])
        scatter[cluster] += sqrt(_squared_row_distance(X, row, means, cluster))

    # The reference uses isclose(value, 0), which has only an absolute term.
    comptime zero_tolerance = 1e-8
    var all_scatter_close_to_zero = True
    for cluster in range(clusters):
        scatter[cluster] /= Float64(partition.counts[Item(cluster)])
        all_scatter_close_to_zero &= scatter[cluster] <= zero_tolerance
    if all_scatter_close_to_zero:
        return 0.0

    var worst = List[Float64](length=clusters, fill=0.0)
    var all_separation_close_to_zero = True
    for first in range(clusters):
        for second in range(first + 1, clusters):
            var separation = sqrt(
                _squared_row_distance(means, first, means, second)
            )
            all_separation_close_to_zero &= separation <= zero_tolerance
            # The oracle replaces zero separations with infinity, even for
            # distinct clusters with the same centroid.
            var denominator = inf[DType.float64]() if separation == 0.0 else separation
            var ratio = (scatter[first] + scatter[second]) / denominator
            if isnan(ratio):
                worst[first] = ratio
                worst[second] = ratio
            else:
                if ratio > worst[first]:
                    worst[first] = ratio
                if ratio > worst[second]:
                    worst[second] = ratio

    if all_separation_close_to_zero:
        return 0.0
    var total: Float64 = 0.0
    for cluster in range(clusters):
        total += worst[cluster]
    return total / Float64(clusters)
