"""Dense HDBSCAN mutual reachability and single linkage."""
# Adapted from scikit-learn (BSD-3-Clause). See LICENSES/scikit-learn.txt.

import numojo as nm
from std.builtin.sort import sort
from std.math import abs, isfinite, isnan, max, min, sqrt
from std.sys import num_logical_cores
from moxie.utils.extmath import pow_float64
from moxie._linalg import covariance_inverse
from moxie.cluster._agglomerative import _root
from moxie.cluster._centroid_selection import count_order
from moxie.cluster._contracts import MergeTree, validate_matrix
from moxie.neighbors._distance import Metric, NormalizedCosine, at, inferred_mahalanobis_VI
from moxie.neighbors._metrics import ball_eligible, kd_eligible
from moxie.neighbors._unsupervised import NearestNeighbors


comptime HDBSCANDistance = def(nm.NDArray[DType.float64], Int, Int) thin raises -> Float64


def _uses_sliced_pairwise(n_jobs: Int) -> Bool:
    # Negative requests resolve to max(1, logical_cores + 1 + n_jobs).
    return n_jobs > 1 or (n_jobs < 0 and n_jobs > -num_logical_cores())


def callable_feature_distance(
    X: nm.NDArray[DType.float64], metric: HDBSCANDistance, i: Int, j: Int,
    *, mirror: Bool = True,
) raises -> Float64:
    var distance: Float64
    if mirror and j < i:
        distance = metric(X, j, i)
    else:
        distance = metric(X, i, j)
    if isnan(distance) or distance < 0:
        raise Error("ValueError: HDBSCAN metric produced an undefined or negative distance")
    return distance


@fieldwise_init
struct _Edge(ImplicitlyCopyable):
    var source: Int
    var target: Int
    var distance: Float64


def _validate_linkage_options(n: Int, min_samples: Int, alpha: Float64) raises:
    if n < 2:
        raise Error("ValueError: HDBSCAN requires more than one sample")
    if min_samples < 1 or min_samples > n:
        raise Error("ValueError: min_samples must lie between 1 and the sample count")
    if not isfinite(alpha) or alpha <= 0:
        raise Error("ValueError: alpha must be finite and positive")


def _validate_distances[dtype: DType](
    distances: nm.NDArray[dtype], min_samples: Int, alpha: Float64
) raises:
    validate_matrix(distances)
    var n = distances.shape[0]
    if n != distances.shape[1]:
        raise Error("ValueError: precomputed distances must be square")
    _validate_linkage_options(n, min_samples, alpha)
    for i in range(n):
        for j in range(i + 1):
            var left = Float64(distances.item(i, j))
            var right = Float64(distances.item(j, i))
            if isnan(left) or isnan(right):
                raise Error("ValueError: NaN values found in precomputed distances")
            # Check both orientations, as in allclose(distances, distances.T).
            if left != right and (
                not isfinite(left) or not isfinite(right)
                or abs(left - right) > 1e-9 + 1e-7 * min(abs(left), abs(right))
            ):
                raise Error("ValueError: precomputed distances must be symmetric")


def _core_distances[Distance: def(Int, Int) raises -> Float64](
    n: Int, min_samples: Int, distance: Distance
) raises -> List[Float64]:
    var core = List[Float64](capacity=n)
    var row = List[Float64](capacity=n)
    for i in range(n):
        row.clear()
        for j in range(n):
            var value = distance(i, j)
            # NumPy partitions NaN distances after all defined distances.
            if not isnan(value):
                row.append(value)
        if len(row) < min_samples:
            raise Error("ValueError: HDBSCAN row has fewer than min_samples defined distances")
        sort(row)
        core.append(row[min_samples - 1])
    return core^


def _prim_edges[track_source: Bool, Distance: def(Int, Int) raises -> Float64](
    core: List[Float64], distance: Distance
) raises -> List[_Edge]:
    var n = len(core)
    var edges = List[_Edge](capacity=n - 1)
    var visited = List[Bool](capacity=n)
    var best = List[Float64](capacity=n)
    var sources = List[Int]()
    for _ in range(n):
        visited.append(False)
        best.append(Float64("inf"))
        comptime if track_source:
            sources.append(0)
    var current = 0
    for _ in range(n - 1):
        visited[current] = True
        var next_node = -1
        var closest = Float64("inf")
        for j in range(n):
            if visited[j]:
                continue
            var reachability = max(core[current], core[j])
            var pair_distance = distance(current, j)
            # With defined cores, the reference maximum ignores a NaN pair.
            if pair_distance > reachability:
                reachability = pair_distance
            if reachability < best[j]:
                best[j] = reachability
                comptime if track_source:
                    sources[j] = current
            if next_node == -1 or best[j] < closest:
                next_node = j
                closest = best[j]
        var source = current
        comptime if track_source:
            source = sources[next_node]
        # The brute reference records the last visited sample as the source.
        edges.append(_Edge(source, next_node, closest))
        current = next_node
    return edges^


def _single_linkage(edges: List[_Edge]) raises -> MergeTree:
    var n = len(edges) + 1
    var weights = nm.zeros[DType.float64](nm.Shape(n - 1))
    for i in range(n - 1):
        weights.unsafe_set(i, edges[i].distance)
    var order = count_order(weights)
    var parents = List[Int](capacity=2 * n - 1)
    for i in range(2 * n - 1):
        parents.append(i)
    var children = nm.zeros[DType.int64](nm.Shape(n - 1, 2))
    var heights = nm.zeros[DType.float64](nm.Shape(n - 1))
    for i in range(n - 1):
        var edge = edges[Int(order.item(i))]
        var left = _root(parents, edge.source)
        var right = _root(parents, edge.target)
        children[nm.Item(i, 0)] = Int64(left)
        children[nm.Item(i, 1)] = Int64(right)
        heights.unsafe_set(i, edge.distance)
        parents[left] = n + i
        parents[right] = n + i
    return MergeTree(children^, n, 1, None, heights^)


def dense_brute_hierarchy[dtype: DType](
    distances: nm.NDArray[dtype], min_samples: Int, alpha: Float64 = 1
) raises -> MergeTree:
    """Build the dense precomputed brute hierarchy without mutating distances."""
    _validate_distances(distances, min_samples, alpha)
    def distance(i: Int, j: Int) raises {imm distances, imm alpha} -> Float64:
        return Float64(distances.item(i, j)) / alpha

    var core = _core_distances(distances.shape[0], min_samples, distance)
    return _single_linkage(_prim_edges[False](core, distance))


def dense_callable_hierarchy(
    X: nm.NDArray[DType.float64], min_samples: Int, alpha: Float64,
    metric: HDBSCANDistance, *, n_jobs: Int,
) raises -> MergeTree:
    _validate_linkage_options(X.shape[0], min_samples, alpha)

    # Sliced pairwise queries pass distinct X and Y arrays to the callable
    # backend and evaluate both orientations, even during the core-distance pass.
    var mirror = not _uses_sliced_pairwise(n_jobs)
    def distance(i: Int, j: Int) raises {imm X, imm metric, imm alpha, imm mirror} -> Float64:
        return callable_feature_distance(X, metric, i, j, mirror=mirror) / alpha

    var core = _core_distances(X.shape[0], min_samples, distance)
    return _single_linkage(_prim_edges[False](core, distance))


def _tree_core_distances(
    X: nm.NDArray[DType.float64],
    min_samples: Int,
    metric: Metric[DType.float64],
    algorithm: String,
    leaf_size: Int,
) raises -> List[Float64]:
    var neighbors = NearestNeighbors(
        min_samples, algorithm=algorithm, leaf_size=leaf_size, metric_params=metric.copy()
    )
    _ = neighbors.fit(X)
    var n = X.shape[0]
    var core = List[Float64](capacity=n)
    # Bound top-k storage even when min_samples is the entire training set.
    comptime batch_size = 16
    for start in range(0, n, batch_size):
        var stop = min(start + batch_size, n)
        var block = X[start:stop, 0:X.shape[1]]
        var result = neighbors.kneighbors(block)
        ref distances = result.distances.value()
        for i in range(stop - start):
            var value = distances.item(i, min_samples - 1)
            if not isfinite(value):
                raise Error("ValueError: nonfinite HDBSCAN core distance")
            core.append(value)
    return core^


def _brute_braycurtis(
    X: nm.NDArray[DType.float64], i: Int, j: Int,
    weights: Optional[nm.NDArray[DType.float64]],
) raises -> Float64:
    # scipy.pdist uses |x + y|. The neighbors tree metric uses |x| + |y|.
    var numerator = Float64(0)
    var denominator = Float64(0)
    for feature in range(X.shape[1]):
        var left = X.item(i, feature)
        var right = X.item(j, feature)
        var weight: Float64 = 1
        if weights:
            ref values = weights.value()
            weight = values.unsafe_get(feature * Int(values.strides[0]))
        numerator += weight * abs(left - right)
        denominator += weight * abs(left + right)
    return numerator / denominator


def _weighted_additive_distance[squared: Bool](
    X: nm.NDArray[DType.float64], i: Int, j: Int,
    weights: nm.NDArray[DType.float64],
) raises -> Float64:
    var total: Float64 = 0
    for feature in range(X.shape[1]):
        var left = X.item(i, feature)
        var right = X.item(j, feature)
        var delta = left - right
        var weight = weights.unsafe_get(feature * Int(weights.strides[0]))
        comptime if squared:
            total += weight * delta * delta
        else:
            var scale = abs(left) + abs(right)
            if scale != 0:
                total += weight * abs(delta) / scale
    return total


def _weighted_minkowski_distance(
    X: nm.NDArray[DType.float64], i: Int, j: Int,
    weights: nm.NDArray[DType.float64], p: Float64,
) raises -> Float64:
    # SciPy applies weights after the power, so zero times infinity is NaN.
    var total: Float64 = 0
    var stride = Int(weights.strides[0])
    for feature in range(X.shape[1]):
        var delta = abs(at(X, i, feature) - at(X, j, feature))
        var powered = delta
        if p == 2:
            powered = delta * delta
        elif p != 1:
            powered = pow_float64(delta, p)
        total += weights.unsafe_get(feature * stride) * powered
    if p == 1:
        return total
    if p == 2:
        return sqrt(total)
    return pow_float64(total, 1 / p)


struct _WeightedCorrelation(Movable):
    """Prepare normalized feature weights and per-row correlation statistics."""

    var weights: nm.NDArray[DType.float64]
    var means: nm.NDArray[DType.float64]
    var squared_norms: nm.NDArray[DType.float64]

    def __init__(
        out self, X: nm.NDArray[DType.float64],
        weights: nm.NDArray[DType.float64], centered: Bool,
    ) raises:
        var features = X.shape[1]
        if weights.ndim != 1 or weights.shape[0] != features:
            raise Error("ValueError: HDBSCAN correlation weights must match features")
        self.weights = nm.empty[DType.float64](nm.Shape(features))
        var weight_stride = Int(weights.strides[0])
        for feature in range(features):
            var weight = weights.unsafe_get(feature * weight_stride)
            if not isfinite(weight) or weight < 0:
                raise Error("ValueError: HDBSCAN correlation weights must be finite and nonnegative")
            self.weights.unsafe_set(feature, weight)
        var total = 0.0 + numpy_pairwise_sum(self.weights, 0, features)
        if total == 0 or not isfinite(total):
            raise Error("ValueError: HDBSCAN correlation weights must have a finite positive sum")
        for feature in range(features):
            self.weights.unsafe_set(feature, self.weights.unsafe_get(feature) / total)

        self.means = nm.empty[DType.float64](nm.Shape(X.shape[0]))
        self.squared_norms = nm.empty[DType.float64](nm.Shape(X.shape[0]))
        for row in range(X.shape[0]):
            var mean: Float64 = 0
            if centered:
                # SciPy rounds the weighted mean in the original coordinates.
                for feature in range(features):
                    mean += at(X, row, feature) * self.weights.unsafe_get(feature)
            self.means.unsafe_set(row, mean)
            var squared_norm: Float64 = 0
            for feature in range(features):
                var weight = self.weights.unsafe_get(feature)
                if weight > 0:
                    var value = at(X, row, feature) - mean
                    squared_norm += value * (value * weight)
            self.squared_norms.unsafe_set(row, squared_norm)

    def distance(self, X: nm.NDArray[DType.float64], i: Int, j: Int) raises -> Float64:
        var left_mean = self.means.unsafe_get(i)
        var right_mean = self.means.unsafe_get(j)
        var cross: Float64 = 0
        for feature in range(X.shape[1]):
            var weight = self.weights.unsafe_get(feature)
            if weight > 0:
                var left = at(X, i, feature) - left_mean
                var right = at(X, j, feature) - right_mean
                cross += left * (right * weight)
        var scale = sqrt(self.squared_norms.unsafe_get(i) * self.squared_norms.unsafe_get(j))
        var distance = 1 - cross / scale
        return min(Float64(2), max(Float64(0), distance)) if isfinite(distance) else Float64("nan")


def _scipy_boolean_metric(name: String) -> Bool:
    return name in ("dice", "jaccard", "rogerstanimoto", "russellrao", "sokalsneath", "yule")


def _weighted_boolean_distance(
    X: nm.NDArray[DType.float64], i: Int, j: Int,
    name: String, weights: nm.NDArray[DType.float64], weight_sum: Float64,
) raises -> Float64:
    var both_true: Float64 = 0
    var both_false: Float64 = 0
    var left_only: Float64 = 0
    var right_only: Float64 = 0
    var different: Float64 = 0
    var either_true: Float64 = 0
    var stride = Int(weights.strides[0])
    for feature in range(X.shape[1]):
        var left = at(X, i, feature) != 0
        var right = at(X, j, feature) != 0
        var weight = weights.unsafe_get(feature * stride)
        if left or right:
            either_true += weight
        if left != right:
            different += weight
            if left:
                left_only += weight
            else:
                right_only += weight
        elif left:
            both_true += weight
        else:
            both_false += weight

    if name == "dice":
        return different / (2 * both_true + different)
    if name == "jaccard":
        return 0 if either_true == 0 else different / either_true
    if name == "rogerstanimoto":
        return 2 * different / (weight_sum + different)
    if name == "russellrao":
        return (weight_sum - both_true) / weight_sum
    if name == "sokalsneath":
        return 2 * different / (2 * different + both_true)
    var mismatch_product = left_only * right_only
    return 0 if mismatch_product == 0 else (
        2 * mismatch_product / (both_true * both_false + mismatch_product)
    )


def _pairwise_squared_norms[mask_missing: Bool = False](
    X: nm.NDArray[DType.float64], missing_values: Float64 = 0,
) raises -> nm.NDArray[DType.float64]:
    # Brute linkage and medoid preparation both pass contiguous rows.
    # Match the locked NumPy einsum's two-lane contiguous reduction.
    # Copyright (c) 2011 Mark Wiebe and the University of British Columbia.
    # NumPy BSD-3-Clause license distributed as licenses/random-NumPy.txt.
    var features = X.shape[1]
    var norms = nm.empty[DType.float64](nm.Shape(X.shape[0]))
    var block_end = features // 8 * 8
    var even_end = features // 2 * 2

    def load_pair(offset: Int) {imm X, imm missing_values} -> SIMD[DType.float64, 2]:
        var pair = X.unsafe_load[width=2](offset)
        comptime if mask_missing:
            return pair.eq(SIMD[DType.float64, 2](missing_values)).select(
                SIMD[DType.float64, 2](0), pair,
            )
        else:
            return pair

    for row in range(X.shape[0]):
        var start = row * features
        var lanes = SIMD[DType.float64, 2](0)
        for block in range(0, block_end, 8):
            comptime for pair_index in range(4):
                var pair = load_pair(start + block + (3 - pair_index) * 2)
                lanes += pair * pair
        for feature in range(block_end, even_end, 2):
            var pair = load_pair(start + feature)
            lanes += pair * pair
        if even_end < features:
            var last = X.unsafe_get(start + even_end)
            comptime if mask_missing:
                if last != missing_values:
                    lanes[0] += last * last
            else:
                lanes[0] += last * last
        norms.unsafe_set(row, lanes[0] + lanes[1])
    return norms^


def _masked_euclidean_distance(
    X: nm.NDArray[DType.float64], norms: nm.NDArray[DType.float64],
    i: Int, j: Int, marker: Float64, zero_diagonal: Bool,
) raises -> Float64:
    var dot: Float64 = 0
    var left_correction: Float64 = 0
    var right_correction: Float64 = 0
    var present = 0
    var features = X.shape[1]
    for feature in range(features):
        var left = at(X, i, feature)
        var right = at(X, j, feature)
        if left == marker:
            if right != marker:
                right_correction += right * right
        elif right == marker:
            left_correction += left * left
        else:
            dot = left.fma(right, dot)
            present += 1
    # sklearn masks out pairs with no overlap even on a self-query diagonal.
    if present == 0:
        return Float64("nan")
    if zero_diagonal and i == j:
        return 0
    var squared = (-2 * dot + norms.unsafe_get(i)) + norms.unsafe_get(j)
    squared = (squared - left_correction) - right_correction
    if isnan(squared):
        raise Error("ValueError: HDBSCAN metric produced an undefined distance on shared features")
    if squared < 0:
        squared = 0
    return sqrt((squared / Float64(present)) * Float64(features))


def numpy_pairwise_sum(
    values: nm.NDArray[DType.float64], start: Int, count: Int,
) -> Float64:
    """Sum a contiguous range of prepared Float64 data."""
    # NumPy's contiguous Float64 reduction order (see LICENSES/numpy.txt).
    comptime lanes = 8
    comptime block_size = 128
    if count > block_size:
        var half = (count // 2) // lanes * lanes
        return numpy_pairwise_sum(values, start, half) + numpy_pairwise_sum(
            values, start + half, count - half,
        )

    var total = Float64(-0.0)
    var tail = count - count % lanes
    if tail > 0:
        var partial = values.unsafe_load[lanes](start)
        for feature in range(lanes, tail, lanes):
            partial += values.unsafe_load[lanes](start + feature)
        total = ((partial[0] + partial[1]) + (partial[2] + partial[3])) + (
            (partial[4] + partial[5]) + (partial[6] + partial[7])
        )
    for feature in range(tail, count):
        total += values.unsafe_get(start + feature)
    return total


struct _CenteredCorrelation(Movable):
    """Cache SciPy's row centering and cosine norms without copying the features."""

    var means: nm.NDArray[DType.float64]
    var norms: nm.NDArray[DType.float64]

    def __init__(out self, X: nm.NDArray[DType.float64]) raises:
        self.means = nm.empty[DType.float64](nm.Shape(X.shape[0]))
        self.norms = nm.empty[DType.float64](nm.Shape(X.shape[0]))
        var features = X.shape[1]
        for i in range(X.shape[0]):
            # Linkage and medoid callers both prepare contiguous Float64 rows.
            var mean = (0.0 + numpy_pairwise_sum(X, i * features, features)) / Float64(features)
            self.means.unsafe_set(i, mean)
            var squared_norm: Float64 = 0
            for feature in range(features):
                var centered = at(X, i, feature) - mean
                squared_norm += centered * centered
            self.norms.unsafe_set(i, sqrt(squared_norm))

    def distance(self, X: nm.NDArray[DType.float64], i: Int, j: Int) raises -> Float64:
        var left_mean = self.means.unsafe_get(i)
        var right_mean = self.means.unsafe_get(j)
        var dot: Float64 = 0
        for feature in range(X.shape[1]):
            dot += (at(X, i, feature) - left_mean) * (at(X, j, feature) - right_mean)
        var similarity = dot / (self.norms.unsafe_get(i) * self.norms.unsafe_get(j))
        if isnan(similarity):
            return similarity
        return 1 - min(Float64(1), max(Float64(-1), similarity))


struct BruteFeatureMetric(Movable):
    """Prepare self-query parameters for brute linkage or medoid selection."""

    var _metric: Metric[DType.float64]
    var _weight_sum: Float64
    var _weighted_correlation: Optional[_WeightedCorrelation]
    var _weighted_boolean: Bool
    var _masked_euclidean: Bool
    var _squared_norms: Optional[nm.NDArray[DType.float64]]
    var _centered_correlation: Optional[_CenteredCorrelation]

    def __init__(
        out self, X: nm.NDArray[DType.float64], metric: Metric[DType.float64],
        correlation_centered: Bool, *, pairwise_euclidean: Bool = True,
    ) raises:
        var weight_sum: Float64 = 0
        var name = metric.name
        if name == "correlation" and not correlation_centered and not metric.w:
            raise Error("TypeError: uncentered correlation requires feature weights")
        var hamming = name == "hamming"
        var weighted_boolean = Bool(metric.w) and _scipy_boolean_metric(name)
        self._weighted_correlation = None
        if metric.w and name == "correlation":
            self._weighted_correlation = _WeightedCorrelation(
                X, metric.w.value(), correlation_centered,
            )
        elif metric.w and (
            hamming or weighted_boolean
            or name in ("braycurtis", "canberra", "chebyshev", "sqeuclidean")
        ):
            ref weights = metric.w.value()
            var label = "Hamming" if name == "hamming" else name
            if weights.ndim != 1 or weights.shape[0] != X.shape[1]:
                raise Error(t"ValueError: HDBSCAN {label} weights must match features")
            for feature in range(X.shape[1]):
                var weight = weights.unsafe_get(feature * Int(weights.strides[0]))
                if not isfinite(weight) or weight < 0:
                    raise Error(t"ValueError: HDBSCAN {label} weights must be finite and nonnegative")
                if hamming or name == "rogerstanimoto" or name == "russellrao":
                    weight_sum += weight
            if hamming and (weight_sum == 0 or not isfinite(weight_sum)):
                raise Error(t"ValueError: HDBSCAN {label} weights must have a finite positive sum")
        else:
            metric.validate_features(X.shape[1])
        if name == "chebyshev" and metric.w:
            # Infinite-order weighted Minkowski includes exactly the positive-weight coordinates.
            self._metric = Metric[DType.float64]("minkowski", p=Float64("inf"), w=metric.w)
        elif name == "mahalanobis":
            var prepared = metric.copy()
            if not prepared.VI:
                var precision = inferred_mahalanobis_VI(X)
                prepared.VI = precision^
            self._metric = prepared^
        else:
            self._metric = metric.self_query_metric(X)
        self._weight_sum = weight_sum
        self._weighted_boolean = weighted_boolean
        self._masked_euclidean = name == "nan_euclidean" and not isnan(metric.missing_values)
        self._squared_norms = None
        self._centered_correlation = None
        # HDBSCAN has removed all nonfinite feature rows before this stage.
        if self._masked_euclidean:
            self._squared_norms = _pairwise_squared_norms[True](X, metric.missing_values)
        elif (name == "euclidean" and pairwise_euclidean) or name == "nan_euclidean":
            self._squared_norms = _pairwise_squared_norms(X)
        elif name == "correlation" and not metric.w:
            self._centered_correlation = _CenteredCorrelation(X)

    def distance(
        self, X: nm.NDArray[DType.float64], i: Int, j: Int, *,
        zero_diagonal: Bool = True, mirror_weighted_correlation: Bool = True,
    ) raises -> Float64:
        """Evaluate a pair from data already normalized for the cosine metric."""
        if zero_diagonal and i == j and not self._masked_euclidean:
            return 0
        if self._weighted_correlation:
            # SciPy pdist mirrors the upper triangle, while cdist weights
            # the second operand for each ordered pair independently.
            if mirror_weighted_correlation and j < i:
                return self._weighted_correlation.value().distance(X, j, i)
            return self._weighted_correlation.value().distance(X, i, j)
        if self._centered_correlation:
            return self._centered_correlation.value().distance(X, i, j)
        if self._metric.name == "mahalanobis":
            ref precision = self._metric.VI.value()
            var features = X.shape[1]
            var squared: Float64 = 0
            for row in range(features):
                # SciPy rounds each row of VI @ delta before taking the final dot.
                var projected: Float64 = 0
                for column in range(features):
                    var delta = at(X, i, column) - at(X, j, column)
                    projected += delta * at(precision, row, column)
                squared += (at(X, i, row) - at(X, j, row)) * projected
            return sqrt(squared)
        if self._squared_norms:
            ref norms = self._squared_norms.value()
            if self._masked_euclidean:
                return _masked_euclidean_distance(
                    X, norms, i, j, self._metric.missing_values, zero_diagonal,
                )
            # sklearn adds the two norms separately after its BLAS product.
            # Evaluate one pair at a time to keep pairwise storage bounded.
            var dot: Float64 = 0
            for feature in range(X.shape[1]):
                dot = at(X, i, feature).fma(at(X, j, feature), dot)
            var squared = (-2 * dot + norms.unsafe_get(i)) + norms.unsafe_get(j)
            if squared < 0:
                squared = 0
            if self._metric.name == "nan_euclidean":
                # Every feature is present with the default missing marker.
                var count = Float64(X.shape[1])
                squared = (squared / count) * count
            return sqrt(squared)
        if self._metric.name == "hamming" and self._weight_sum > 0:
            ref weights = self._metric.w.value()
            var mismatched: Float64 = 0
            for feature in range(X.shape[1]):
                if X.item(i, feature) != X.item(j, feature):
                    mismatched += weights.unsafe_get(feature * Int(weights.strides[0]))
            return mismatched / self._weight_sum
        if self._metric.name == "cosine":
            return NormalizedCosine().distance(X, i, X, j)
        if self._metric.name == "braycurtis":
            return _brute_braycurtis(X, i, j, self._metric.w)
        if self._weighted_boolean:
            return _weighted_boolean_distance(
                X, i, j, self._metric.name, self._metric.w.value(), self._weight_sum,
            )
        if self._metric.w:
            if self._metric.name == "minkowski" and isfinite(self._metric.p):
                return _weighted_minkowski_distance(
                    X, i, j, self._metric.w.value(), self._metric.p,
                )
            if self._metric.name == "canberra":
                return _weighted_additive_distance[False](X, i, j, self._metric.w.value())
            if self._metric.name == "sqeuclidean":
                return _weighted_additive_distance[True](X, i, j, self._metric.w.value())
        return self._metric.distance(X, i, X, j)


def _tree_feature_hierarchy(
    X: nm.NDArray[DType.float64],
    min_samples: Int,
    alpha: Float64,
    metric: Metric[DType.float64],
    backend: String,
    leaf_size: Int,
) raises -> MergeTree:
    metric.validate_features(X.shape[1])
    metric.validate_cross_query()
    # Only the Prim scan scales pair distances by alpha.
    var core = _tree_core_distances(X, min_samples, metric, backend, leaf_size)
    def scaled_pair(i: Int, j: Int) raises {imm X, imm metric, imm alpha} -> Float64:
        var value = metric.distance(X, i, X, j) / alpha
        if not isfinite(value) or value < 0:
            raise Error("ValueError: HDBSCAN tree metric produced a nonfinite or negative distance")
        return value

    return _single_linkage(_prim_edges[True](core, scaled_pair))


def _feature_hierarchy(
    X: nm.NDArray[DType.float64],
    min_samples: Int,
    alpha: Float64,
    metric: Metric[DType.float64],
    algorithm: String,
    leaf_size: Int,
    n_jobs: Int,
    correlation_centered: Bool,
    pairwise_euclidean: Bool,
) raises -> MergeTree:
    if metric.name == "precomputed":
        raise Error("ValueError: feature linkage requires a feature metric")

    var backend = algorithm
    if algorithm == "auto":
        if kd_eligible(metric) or metric.name == "chebyshev":
            backend = "kd_tree"
        elif ball_eligible(metric):
            backend = "ball_tree"
        else:
            backend = "brute"
    elif algorithm != "brute" and algorithm != "kd_tree" and algorithm != "ball_tree":
        raise Error("ValueError: invalid HDBSCAN algorithm")

    if backend == "brute":
        if metric.name == "mahalanobis" and metric.V:
            raise Error("ValueError: brute Mahalanobis accepts VI, not covariance V")
        var prepared = BruteFeatureMetric(
            X, metric, correlation_centered, pairwise_euclidean=pairwise_euclidean,
        )
        # A pair of empty rows has a zero denominator, including when feature
        # weights exclude every nonzero coordinate in those rows.
        var empty_row_pairs = metric.name in ("braycurtis", "dice", "sokalsneath")
        var nan_euclidean = metric.name == "nan_euclidean"
        var may_have_undefined_diagonal = empty_row_pairs or metric.name in (
            "correlation", "seuclidean",
        )
        # A Mahalanobis quadratic form can be negative for distinct rows
        # even when the diagonal is defined.
        var weighted_minkowski = metric.name == "minkowski" and Bool(metric.w) and isfinite(metric.p)
        var allow_undefined_pair = may_have_undefined_diagonal or metric.name == "mahalanobis" or (
            nan_euclidean and not isnan(metric.missing_values)
        ) or weighted_minkowski
        # Sliced pairwise queries evaluate self-distances that self-queries skip.
        var compute_diagonal = metric.name == "cosine" or nan_euclidean or may_have_undefined_diagonal or (
            Bool(metric.w) and _scipy_boolean_metric(metric.name)
        )
        var sliced = _uses_sliced_pairwise(n_jobs)
        var zero_diagonal = not compute_diagonal or not sliced

        def brute_distance(
            i: Int, j: Int,
        ) raises {imm X, imm prepared, imm alpha, imm zero_diagonal, imm allow_undefined_pair, imm sliced} -> Float64:
            var value = prepared.distance(
                X, i, j, zero_diagonal=zero_diagonal,
                mirror_weighted_correlation=not sliced,
            )
            if value < 0 or (isnan(value) and not allow_undefined_pair):
                raise Error("ValueError: HDBSCAN metric produced an undefined or negative distance")
            return value / alpha

        var core = _core_distances(X.shape[0], min_samples, brute_distance)
        return _single_linkage(_prim_edges[False](core, brute_distance))

    if metric.name == "correlation":
        var tree_name = "KDTree" if backend == "kd_tree" else "BallTree"
        raise Error(t"ValueError: {tree_name} does not support correlation distance")
    if metric.name == "hamming" and metric.w:
        if backend == "kd_tree":
            raise Error("ValueError: KDTree does not support Hamming distance")
        raise Error("TypeError: BallTree Hamming does not accept feature weights; use algorithm='brute'")
    if metric.w:
        var name = metric.name
        if _scipy_boolean_metric(name) or name == "sokalmichener":
            if backend == "kd_tree" or name == "yule":
                raise Error(t"ValueError: {backend} does not support {name} distance")
            raise Error(t"TypeError: {backend} {name} does not accept feature weights; use algorithm='brute'")
        if name == "chebyshev" or (backend == "ball_tree" and name in ("braycurtis", "canberra")):
            raise Error(t"TypeError: {backend} {name} does not accept feature weights; use algorithm='brute'")
    if backend == "ball_tree" and metric.name == "mahalanobis" and not metric.VI and metric.V:
        # Share one precision matrix between tree queries and the Prim scan.
        var prepared = Metric[DType.float64](
            "mahalanobis", VI=covariance_inverse(metric.V.value())
        )
        return _tree_feature_hierarchy(X, min_samples, alpha, prepared, backend, leaf_size)
    return _tree_feature_hierarchy(X, min_samples, alpha, metric, backend, leaf_size)


def dense_feature_hierarchy[dtype: DType](
    X: nm.NDArray[dtype],
    min_samples: Int,
    metric: Metric[DType.float64],
    *,
    alpha: Float64 = 1,
    algorithm: String = "auto",
    leaf_size: Int = 40,
    n_jobs: Int = 1,
    correlation_centered: Bool = True,
    pairwise_euclidean: Bool = True,
) raises -> MergeTree:
    """Build a dense hierarchy from finite, borrowed Float32 or Float64 features."""
    validate_matrix(X)
    _validate_linkage_options(X.shape[0], min_samples, alpha)
    if leaf_size < 1:
        raise Error("ValueError: leaf_size must be positive")

    # Brute cosine normalizes an owned buffer. Other metrics can borrow
    # contiguous Float64 input directly.
    var normalize_cosine = metric.name == "cosine" and (
        algorithm == "auto" or algorithm == "brute"
    )
    comptime if dtype == DType.float64:
        if X.is_c_contiguous() and not normalize_cosine:
            for i in range(X.size):
                if not isfinite(X.unsafe_get(i)):
                    raise Error("ValueError: HDBSCAN linkage requires finite features")
            ref features = rebind[nm.NDArray[DType.float64]](X)
            return _feature_hierarchy(
                features, min_samples, alpha, metric, algorithm, leaf_size, n_jobs,
                correlation_centered, pairwise_euclidean,
            )
    var features = nm.empty[DType.float64](X.shape)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            var value = Float64(X.item(i, j))
            if not isfinite(value):
                raise Error("ValueError: HDBSCAN linkage requires finite features")
            features.unsafe_set(i * X.shape[1] + j, value)
    if normalize_cosine:
        NormalizedCosine.normalize_rows(features)
    return _feature_hierarchy(
        features, min_samples, alpha, metric, algorithm, leaf_size, n_jobs,
        correlation_centered, pairwise_euclidean,
    )
