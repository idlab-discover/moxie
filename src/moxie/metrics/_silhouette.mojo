# Clustering semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Silhouette coefficients for dense features or precomputed distances."""

from std.math import abs, inf, isfinite, isnan, max, min

from moxie.utils._random import RandomState, check_random_state
from moxie.metrics._clustering import _Partition, _cluster_index
from moxie.neighbors._distance import Metric, at
from numojo import Item, NDArray, Shape, zeros
from moxie.utils.validation import check_consistent_length


def _silhouette_metric[dtype: DType](
    name: String, p: Optional[Float64],
) raises -> Metric[dtype]:
    if p and name != "minkowski":
        raise Error("ValueError: p is only supported with metric=minkowski")
    for supported in [
        "euclidean", "l2", "sqeuclidean", "manhattan", "l1", "cityblock",
        "cosine", "minkowski", "chebyshev", "precomputed",
    ]:
        if name == supported:
            return Metric[dtype](name, p=p.or_else(2.0))
    raise Error("ValueError: unsupported silhouette metric: " + name)


def _silhouette_partition[dtype: DType](
    X: NDArray[dtype], labels: Some[Movable], precomputed: Bool,
) raises -> _Partition:
    comptime assert (
        dtype == DType.float32 or dtype == DType.float64 or dtype.is_integral()
    ), "expected a Float32, Float64, or integer array"
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise Error("ValueError: X must be a nonempty rank-two matrix")
    if precomputed and X.shape[0] != X.shape[1]:
        raise Error("ValueError: precomputed distances must be square")
    var partition = _cluster_index(labels)
    check_consistent_length(X.shape[0], partition.inverse.size)
    for row in range(X.shape[0]):
        for column in range(X.shape[1]):
            if not isfinite(at(X, row, column)):
                raise Error("ValueError: X must contain only finite values")
    return partition^


def _sample_order(
    samples: Int, sample_size: Int, mut rng: RandomState,
) raises -> List[Int]:
    var permuted = rng.permutation(samples)
    var order = List[Int](capacity=min(samples, sample_size))
    for i in range(min(samples, sample_size)):
        order.append(Int(permuted[Item(i)]))
    return order^


def _requested_size(sample_size: Optional[Int]) raises -> Int:
    var size = sample_size.or_else(0)
    if sample_size and size < 1:
        raise Error("ValueError: sample_size must be positive")
    return size


def _silhouette_samples[
    dtype: DType,
    MetricFn: def(NDArray[dtype], NDArray[dtype], Int, Int) raises -> Float64,
](
    X: NDArray[dtype], partition: _Partition, order: List[Int], metric: MetricFn,
    *, precomputed: Bool = False,
) raises -> NDArray[DType.float64]:
    var samples = len(order)
    var selected_clusters = List[Int](length=partition.counts.size, fill=-1)
    var counts = List[Int]()
    var assignments = List[Int](capacity=samples)
    for row in order:
        var original = Int(partition.inverse[Item(row)])
        var cluster = selected_clusters[original]
        if cluster == -1:
            cluster = len(counts)
            selected_clusters[original] = cluster
            counts.append(0)
        counts[cluster] += 1
        assignments.append(cluster)
    if len(counts) < 2 or len(counts) >= samples:
        raise Error("ValueError: expected between 2 and n_samples - 1 clusters")

    if precomputed:
        # The reference accepts a floating diagonal within 100 machine epsilons.
        comptime tolerance = (
            100 * 1.1920928955078125e-7 if dtype == DType.float32
            else 100 * 2.220446049250313e-16 if dtype == DType.float64 else 0.0
        )
        for row in order:
            if abs(at(X, row, row)) > tolerance:
                raise Error("ValueError: precomputed distances must have a zero diagonal")

    var result = zeros[DType.float64](Shape(samples))
    var sums = List[Float64](length=len(counts), fill=0.0)
    for i in range(samples):
        var row = order[i]
        for cluster in range(len(sums)):
            sums[cluster] = 0.0
        for j in range(samples):
            var column = order[j]
            var distance = metric(X, X, row, column)
            sums[assignments[j]] += distance

        var own = assignments[i]
        if counts[own] == 1:
            continue
        var within = sums[own] / Float64(counts[own] - 1)
        var nearest = inf[DType.float64]()
        for cluster in range(len(counts)):
            if cluster != own:
                nearest = min(nearest, sums[cluster] / Float64(counts[cluster]))
        var scale = max(within, nearest)
        if scale != 0.0:
            var score = (nearest - within) / scale
            if not isnan(score):
                result[Item(i)] = score
    return result^


def _named_silhouette_samples[dtype: DType](
    X: NDArray[dtype], partition: _Partition, metric: Metric[dtype], order: List[Int],
) raises -> NDArray[DType.float64]:
    var precomputed = metric.name == "precomputed"

    def distance(
        left: NDArray[dtype], right: NDArray[dtype], row: Int, column: Int,
    ) raises {imm precomputed, imm metric} -> Float64:
        if precomputed:
            var value = at(left, row, column)
            if value < 0:
                raise Error("ValueError: precomputed distances must be nonnegative")
            return value
        # Self-distance is zero even for zero feature vectors under cosine.
        return 0.0 if row == column else metric.distance(left, row, right, column)

    return _silhouette_samples(X, partition, order, distance, precomputed=precomputed)


def silhouette_samples[dtype: DType](
    X: NDArray[dtype], labels: Some[Movable], *,
    metric: String = "euclidean", p: Optional[Float64] = None,
) raises -> NDArray[DType.float64]:
    """Return one silhouette coefficient per row, in input order."""
    var distance = _silhouette_metric[dtype](metric, p)
    var partition = _silhouette_partition(X, labels, distance.name == "precomputed")
    return _named_silhouette_samples(X, partition, distance, List[Int](range(X.shape[0])))


def silhouette_samples[
    dtype: DType,
    MetricFn: def(NDArray[dtype], NDArray[dtype], Int, Int) raises -> Float64,
](
    X: NDArray[dtype], labels: Some[Movable], *, metric: MetricFn,
) raises -> NDArray[DType.float64]:
    """Use a native symmetric distance callback for the per-row coefficients."""
    var partition = _silhouette_partition(X, labels, False)
    return _silhouette_samples(X, partition, List[Int](range(X.shape[0])), metric)


def _mean_silhouette(values: NDArray[DType.float64]) raises -> Float64:
    var total: Float64 = 0.0
    for i in range(values.size):
        total += values[Item(i)]
    return total / Float64(values.size)


def silhouette_score[dtype: DType](
    X: NDArray[dtype], labels: Some[Movable], *,
    metric: String = "euclidean", sample_size: Optional[Int] = None,
    random_state: Optional[Int] = None, p: Optional[Float64] = None,
) raises -> Float64:
    """Return the mean silhouette coefficient, optionally on a seeded subset."""
    var seed = random_state.or_else(0)
    if seed < 0 or seed > 0xFFFF_FFFF:
        raise Error("ValueError: random_state must be in [0, 2**32 - 1]")
    var requested = _requested_size(sample_size)
    if requested == 0:
        return _mean_silhouette(silhouette_samples(X, labels, metric=metric, p=p))

    var distance = _silhouette_metric[dtype](metric, p)
    var partition = _silhouette_partition(X, labels, distance.name == "precomputed")
    var order: List[Int]
    with check_random_state(random_state) as rng:
        order = _sample_order(X.shape[0], requested, rng[])
    return _mean_silhouette(_named_silhouette_samples(X, partition, distance, order))


def silhouette_score[dtype: DType](
    X: NDArray[dtype], labels: Some[Movable], *,
    mut random_state: RandomState, metric: String = "euclidean",
    sample_size: Optional[Int] = None, p: Optional[Float64] = None,
) raises -> Float64:
    """Return the mean silhouette coefficient, borrowing the sampling stream."""
    var requested = _requested_size(sample_size)
    if requested == 0:
        return _mean_silhouette(silhouette_samples(X, labels, metric=metric, p=p))

    var distance = _silhouette_metric[dtype](metric, p)
    var partition = _silhouette_partition(X, labels, distance.name == "precomputed")
    var order = _sample_order(X.shape[0], requested, random_state)
    return _mean_silhouette(_named_silhouette_samples(X, partition, distance, order))


def silhouette_score[
    dtype: DType,
    MetricFn: def(NDArray[dtype], NDArray[dtype], Int, Int) raises -> Float64,
](
    X: NDArray[dtype], labels: Some[Movable], *, metric: MetricFn,
    sample_size: Optional[Int] = None, random_state: Optional[Int] = None,
) raises -> Float64:
    """Use a native symmetric distance callback, optionally on a seeded subset."""
    var seed = random_state.or_else(0)
    if seed < 0 or seed > 0xFFFF_FFFF:
        raise Error("ValueError: random_state must be in [0, 2**32 - 1]")
    var requested = _requested_size(sample_size)
    if requested == 0:
        return _mean_silhouette(silhouette_samples(X, labels, metric=metric))

    var partition = _silhouette_partition(X, labels, False)
    var order: List[Int]
    with check_random_state(random_state) as rng:
        order = _sample_order(X.shape[0], requested, rng[])
    return _mean_silhouette(_silhouette_samples(X, partition, order, metric))


def silhouette_score[
    dtype: DType,
    MetricFn: def(NDArray[dtype], NDArray[dtype], Int, Int) raises -> Float64,
](
    X: NDArray[dtype], labels: Some[Movable], *, metric: MetricFn,
    mut random_state: RandomState, sample_size: Optional[Int] = None,
) raises -> Float64:
    """Use a native symmetric distance callback and borrow the sampling stream."""
    var requested = _requested_size(sample_size)
    if requested == 0:
        return _mean_silhouette(silhouette_samples(X, labels, metric=metric))

    var partition = _silhouette_partition(X, labels, False)
    var order = _sample_order(X.shape[0], requested, random_state)
    return _mean_silhouette(_silhouette_samples(X, partition, order, metric))
