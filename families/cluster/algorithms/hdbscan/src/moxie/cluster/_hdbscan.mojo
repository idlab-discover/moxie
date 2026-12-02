"""Dense HDBSCAN estimator for Float32 and Float64 inputs."""
# Adapted from scikit-learn (BSD-3-Clause). See LICENSES/scikit-learn.txt.

import numojo as nm
from std.math import isinf, isnan, max
from moxie.cluster._base import Clusterer
from moxie.cluster._contracts import MergeTree, validate_input, validate_matrix
from moxie.utils.validation import not_fitted_error
from moxie.cluster._hdbscan_linkage import (
    BruteFeatureMetric,
    HDBSCANDistance,
    callable_feature_distance,
    dense_brute_hierarchy,
    dense_callable_hierarchy,
    dense_feature_hierarchy,
    numpy_pairwise_sum,
)
from moxie.cluster._hdbscan_tree import FlatClustering, labels_at_cut, tree_to_labels
from moxie.neighbors._distance import Metric, NormalizedCosine
from moxie.warnings import FitWarning

comptime _Matrix = nm.NDArray[DType.float64]
comptime _Indices = nm.NDArray[DType.int64]
comptime _Metric = Metric[DType.float64]
comptime _INFINITE = -2
comptime _MISSING = -3


struct HDBSCANCopy(ImplicitlyCopyable):
    """The pinned copy default requests a FutureWarning."""

    var warn: Bool
    var requested: Bool

    def __init__(out self):
        self.warn = True
        self.requested = False

    @implicit
    def __init__(out self, value: Bool):
        self.warn = False
        self.requested = value

    @implicit
    def __init__(out self, value: String) raises:
        if value != "warn":
            raise Error("ValueError: copy must be a boolean or 'warn'")
        self.warn = True
        self.requested = False


struct HDBSCANParams(Copyable, Movable):
    var min_cluster_size: Int
    var min_samples: Optional[Int]
    var cluster_selection_epsilon: Float64
    var max_cluster_size: Optional[Int]
    var metric: String
    var metric_params: Optional[_Metric]
    var alpha: Float64
    var algorithm: String
    var leaf_size: Int
    var n_jobs: Optional[Int]
    var cluster_selection_method: String
    var allow_single_cluster: Bool
    var store_centers: Optional[String]
    var copy_input: HDBSCANCopy
    var metric_function: Optional[HDBSCANDistance]
    var correlation_centered: Bool

    def __init__(
        out self, min_cluster_size: Int, min_samples: Optional[Int],
        cluster_selection_epsilon: Float64, max_cluster_size: Optional[Int],
        var metric: String, var metric_params: Optional[_Metric], alpha: Float64,
        var algorithm: String, leaf_size: Int, n_jobs: Optional[Int],
        var cluster_selection_method: String, allow_single_cluster: Bool,
        var store_centers: Optional[String], copy_input: HDBSCANCopy,
        metric_function: Optional[HDBSCANDistance] = None,
        correlation_centered: Bool = True,
    ):
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.max_cluster_size = max_cluster_size
        self.metric = metric^
        self.metric_params = metric_params^
        self.alpha = alpha
        self.algorithm = algorithm^
        self.leaf_size = leaf_size
        self.n_jobs = n_jobs
        self.cluster_selection_method = cluster_selection_method^
        self.allow_single_cluster = allow_single_cluster
        self.store_centers = store_centers^
        self.copy_input = copy_input
        self.metric_function = metric_function
        self.correlation_centered = correlation_centered


def _raw_tree(
    tree: MergeTree, finite_rows: List[Int], outliers: List[Int], n_samples: Int
) raises -> MergeTree:
    var children = nm.empty[DType.int64](nm.Shape(n_samples - 1, 2))
    var heights = nm.full[DType.float64](nm.Shape(n_samples - 1), Float64("inf"))
    ref finite_heights = tree.distances.value()
    var n_finite = len(finite_rows)
    for row in range(n_finite - 1):
        for side in range(2):
            var child = Int(tree.children.item(row, side))
            var raw = finite_rows[child] if child < n_finite else child + len(outliers)
            children.unsafe_set(2 * row + side, Int64(raw))
        heights.unsafe_set(row, finite_heights.item(row))
    # Attach excluded leaves above the finite tree at infinity. No cut
    # (including +inf) can join an edge at infinity.
    for i in range(len(outliers)):
        var row = n_finite - 1 + i
        children.unsafe_set(2 * row, Int64(outliers[i]))
        children.unsafe_set(2 * row + 1, Int64(n_samples + row - 1))
    return MergeTree(children^, n_samples, 1, None, heights^)


@fieldwise_init
struct _Centers(Movable):
    var centroids: Optional[_Matrix]
    var medoids: Optional[_Matrix]


def _row_subset[dtype: DType](X: nm.NDArray[dtype], rows: List[Int]) raises -> _Matrix:
    var d = X.shape[1]
    var result = nm.empty[DType.float64](nm.Shape(len(rows), d))
    for i in range(len(rows)):
        for j in range(d):
            result.unsafe_set(i * d + j, Float64(X.item(rows[i], j)))
    return result^


def _validate_pairwise_metric(name: String) raises:
    # These names are accepted by the reference trees only.
    if name == "p" or name == "infinity" or name == "sokalmichener":
        raise Error("ValueError: HDBSCAN pairwise distances do not accept metric " + name)


def _weighted_centers[dtype: DType](
    X: nm.NDArray[dtype], flat: FlatClustering, metric: Optional[_Metric],
    store: String, metric_name: String, metric_function: Optional[HDBSCANDistance],
    correlation_centered: Bool,
) raises -> _Centers:
    var d = X.shape[1]
    var n_clusters = 0
    for i in range(flat.labels.size):
        n_clusters = max(n_clusters, Int(flat.labels.unsafe_get(i)) + 1)
    var groups = List[List[Int]](capacity=n_clusters)
    for _ in range(n_clusters):
        groups.append(List[Int]())
    for i in range(flat.labels.size):
        var label = Int(flat.labels.unsafe_get(i))
        if label >= 0:
            groups[label].append(i)
        elif label == _MISSING:
            # The reference includes -3 in the center count, then indexes
            # the filtered data with a mask in raw row coordinates.
            raise Error("IndexError: HDBSCAN center calculation has excluded feature rows")

    var centroids = Optional[_Matrix]()
    var medoids = Optional[_Matrix]()
    if store == "centroid" or store == "both":
        centroids = nm.zeros[DType.float64](nm.Shape(n_clusters, d))
    if store == "medoid" or store == "both":
        medoids = nm.empty[DType.float64](nm.Shape(n_clusters, d))
    if n_clusters == 0:
        return _Centers(centroids^, medoids^)
    for i in range(flat.labels.size):
        if flat.labels.unsafe_get(i) == _INFINITE:
            raise Error("IndexError: HDBSCAN center calculation has excluded feature rows")
    for cluster in range(n_clusters):
        ref rows = groups[cluster]
        var scratch = nm.empty[DType.float64](nm.Shape(len(rows)))
        if centroids:
            ref centers = centroids.value()
            for i in range(len(rows)):
                scratch.unsafe_set(i, flat.probabilities.unsafe_get(rows[i]))
            var total = 0.0 + numpy_pairwise_sum(scratch, 0, len(rows))
            if total == 0:
                raise Error("ZeroDivisionError: HDBSCAN centroid weights sum to zero")
            # NumPy averages the row-selected, C-contiguous data along axis 0.
            # The weighted products are contiguous along that axis only for d=1.
            if d == 1:
                for i in range(len(rows)):
                    var value = Float64(X.item(rows[i], 0))
                    scratch.unsafe_set(i, value * scratch.unsafe_get(i))
                var weighted_sum = 0.0 + numpy_pairwise_sum(scratch, 0, len(rows))
                centers.unsafe_set(cluster, weighted_sum / total)
            else:
                for i in range(len(rows)):
                    var weight = scratch.unsafe_get(i)
                    for j in range(d):
                        var index = cluster * d + j
                        var value = Float64(X.item(rows[i], j))
                        centers.unsafe_set(index, centers.unsafe_get(index) + weight * value)
                for j in range(d):
                    var index = cluster * d + j
                    centers.unsafe_set(index, centers.unsafe_get(index) / total)
        if medoids:
            _validate_pairwise_metric(metric_name)
            var data = _row_subset(X, rows)
            var prepared = Optional[BruteFeatureMetric]()
            if metric:
                ref named_metric = metric.value()
                if named_metric.name == "mahalanobis" and named_metric.V:
                    raise Error("ValueError: Mahalanobis medoids accept VI, not covariance V")
                prepared = BruteFeatureMetric(
                    data, named_metric, correlation_centered,
                    pairwise_euclidean=metric_name != "minkowski",
                )
                if named_metric.name == "cosine":
                    NormalizedCosine.normalize_rows(data)
            var best = Float64("inf")
            var best_row = 0
            for i in range(len(rows)):
                for j in range(len(rows)):
                    var distance: Float64
                    if metric_function:
                        distance = callable_feature_distance(data, metric_function.value(), i, j)
                    else:
                        distance = prepared.value().distance(data, i, j)
                    scratch.unsafe_set(j, distance * flat.probabilities.unsafe_get(rows[j]))
                var total = 0.0 + numpy_pairwise_sum(scratch, 0, len(rows))
                if isnan(total) or total < best:
                    best = total
                    best_row = i
                if isnan(total):
                    break
            for j in range(d):
                medoids.value().unsafe_set(cluster * d + j, Float64(X.item(rows[best_row], j)))
    return _Centers(centroids^, medoids^)


struct HDBSCAN[dtype: DType = DType.float64](Clusterer, Copyable, Movable):
    comptime Input = nm.NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime Labels = _Indices
    comptime Params = HDBSCANParams

    var params: Self.Params
    var labels_: Self.Labels
    var probabilities_: _Matrix
    var n_features_in_: Int
    var centroids_: Optional[_Matrix]
    var medoids_: Optional[_Matrix]
    var fit_warnings: List[FitWarning]
    var _single_linkage_tree: Optional[MergeTree]

    def __init__(
        out self, min_cluster_size: Int = 5, min_samples: Optional[Int] = None,
        cluster_selection_epsilon: Float64 = 0, max_cluster_size: Optional[Int] = None,
        metric: String = "euclidean", metric_params: Optional[_Metric] = None,
        alpha: Float64 = 1, algorithm: String = "auto", leaf_size: Int = 40,
        n_jobs: Optional[Int] = None, cluster_selection_method: String = "eom",
        allow_single_cluster: Bool = False, store_centers: Optional[String] = None,
        copy: HDBSCANCopy = HDBSCANCopy(),
        *, metric_function: Optional[HDBSCANDistance] = None,
        correlation_centered: Bool = True,
    ) raises:
        comptime assert Self.dtype == DType.float64 or Self.dtype == DType.float32
        self.params = Self.Params(
            min_cluster_size, min_samples, cluster_selection_epsilon, max_cluster_size,
            metric, metric_params.copy(), alpha, algorithm, leaf_size, n_jobs,
            cluster_selection_method, allow_single_cluster, store_centers.copy(), copy,
            metric_function, correlation_centered,
        )
        self.labels_ = nm.empty[DType.int64](nm.Shape(0))
        self.probabilities_ = nm.empty[DType.float64](nm.Shape(0))
        self.n_features_in_ = 0
        self.centroids_ = None
        self.medoids_ = None
        self.fit_warnings = List[FitWarning]()
        self._single_linkage_tree = None

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.params = params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *,
        min_cluster_size: Optional[Int] = None,
        min_samples: Optional[Optional[Int]] = None,
        cluster_selection_epsilon: Optional[Float64] = None,
        max_cluster_size: Optional[Optional[Int]] = None,
        metric: Optional[String] = None,
        metric_params: Optional[Optional[_Metric]] = None,
        alpha: Optional[Float64] = None,
        algorithm: Optional[String] = None,
        leaf_size: Optional[Int] = None,
        n_jobs: Optional[Optional[Int]] = None,
        cluster_selection_method: Optional[String] = None,
        allow_single_cluster: Optional[Bool] = None,
        store_centers: Optional[Optional[String]] = None,
        copy: Optional[HDBSCANCopy] = None,
        metric_function: Optional[Optional[HDBSCANDistance]] = None,
        correlation_centered: Optional[Bool] = None,
    ) raises -> ref[self] Self:
        self.params.min_cluster_size = min_cluster_size.or_else(self.params.min_cluster_size)
        self.params.cluster_selection_epsilon = cluster_selection_epsilon.or_else(self.params.cluster_selection_epsilon)
        self.params.alpha = alpha.or_else(self.params.alpha)
        self.params.leaf_size = leaf_size.or_else(self.params.leaf_size)
        self.params.allow_single_cluster = allow_single_cluster.or_else(self.params.allow_single_cluster)
        self.params.copy_input = copy.or_else(self.params.copy_input)
        self.params.correlation_centered = correlation_centered.or_else(self.params.correlation_centered)
        if min_samples:
            self.params.min_samples = min_samples.value()
        if max_cluster_size:
            self.params.max_cluster_size = max_cluster_size.value()
        if metric:
            self.params.metric = metric.value().copy()
        if metric_params:
            self.params.metric_params = metric_params.value().copy()
        if metric_function:
            self.params.metric_function = metric_function.value()
        if algorithm:
            self.params.algorithm = algorithm.value().copy()
        if n_jobs:
            self.params.n_jobs = n_jobs.value()
        if cluster_selection_method:
            self.params.cluster_selection_method = cluster_selection_method.value().copy()
        if store_centers:
            self.params.store_centers = store_centers.value().copy()
        return self

    def __sklearn_clone__(self) raises -> Self:
        var result = Self()
        result.params = self.params.copy()
        return result^

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self._single_linkage_tree)

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        validate_input[Self](X)
        validate_matrix(X)
        var n_features = X.shape[1]
        ref config = self.params
        var store = config.store_centers.or_else("")
        if config.store_centers and store != "centroid" and store != "medoid" and store != "both":
            raise Error("ValueError: store_centers must be centroid, medoid, both, or None")
        if config.algorithm != "auto" and config.algorithm != "brute" and config.algorithm != "kd_tree" and config.algorithm != "ball_tree":
            raise Error("ValueError: invalid HDBSCAN algorithm")
        if config.leaf_size < 1:
            raise Error("ValueError: leaf_size must be positive")
        # The neighbors engine retains a private legacy distance that neither
        # the reference HDBSCAN trees nor its SciPy pairwise backend support.
        if config.metric == "wminkowski":
            raise Error("ValueError: HDBSCAN does not support metric='wminkowski'")
        var metric_name = "minkowski" if config.metric == "p" else config.metric
        if not config.correlation_centered and metric_name != "correlation":
            raise Error("TypeError: correlation_centered=False requires metric='correlation'")
        var backend = config.algorithm
        if metric_name == "matching":
            if backend != "auto" and backend != "brute":
                raise Error("ValueError: metric='matching' requires algorithm='auto' or 'brute'")
            metric_name = "hamming"
            backend = "brute"
        if backend == "brute":
            _validate_pairwise_metric(config.metric)
        var metric = Optional[_Metric]()
        if metric_name == "callable":
            if not config.metric_function or config.metric_params:
                raise Error("ValueError: metric='callable' requires metric_function without metric_params")
            if config.algorithm != "auto" and config.algorithm != "brute":
                raise Error("ValueError: callable metrics require algorithm='auto' or 'brute'")
        elif config.metric_function:
            raise Error("ValueError: metric_function requires metric='callable'")
        elif config.metric_params:
            ref supplied = config.metric_params.value()
            var declared = _Metric(metric_name, supplied.p, w=supplied.w.copy())
            if declared.name != supplied.name:
                raise Error("ValueError: metric_params name must agree with metric")
            metric = supplied.copy()
        else:
            metric = _Metric(metric_name)

        if backend == "auto" and metric_name == "minkowski":
            # sklearn selects by the declared metric before checking p or w.
            backend = "kd_tree"
        var min_samples = config.min_samples.or_else(config.min_cluster_size)
        var tree: MergeTree
        var finite_rows = List[Int]()
        var outliers = List[Int]()
        var encodings = List[Int]()
        if metric_name == "precomputed":
            if config.store_centers:
                raise Error("ValueError: cannot store centers with precomputed distances")
            if config.algorithm != "auto" and config.algorithm != "brute":
                raise Error("ValueError: precomputed distances require auto or brute")
            tree = dense_brute_hierarchy(X, min_samples, config.alpha)
        else:
            var n_jobs = config.n_jobs.or_else(1)
            if n_jobs == 0:
                raise Error("ValueError: n_jobs must not be zero for feature input")
            for i in range(X.shape[0]):
                var infinity_sign = Float64(0)
                var encoding = 0
                for j in range(X.shape[1]):
                    var value = Float64(X.item(i, j))
                    if isnan(value) or (isinf(value) and infinity_sign == -value):
                        encoding = _MISSING
                        break
                    if isinf(value):
                        infinity_sign = value
                        encoding = _INFINITE
                if encoding == 0:
                    finite_rows.append(i)
                else:
                    outliers.append(i)
                    encodings.append(encoding)
            if config.metric_function:
                tree = dense_callable_hierarchy(
                    _row_subset(X, finite_rows), min_samples, config.alpha,
                    config.metric_function.value(), n_jobs=n_jobs,
                )
            elif len(outliers) == 0:
                tree = dense_feature_hierarchy(
                    X, min_samples, metric.value(), alpha=config.alpha,
                    algorithm=backend, leaf_size=config.leaf_size, n_jobs=n_jobs,
                    correlation_centered=config.correlation_centered,
                    pairwise_euclidean=metric_name != "minkowski",
                )
            else:
                tree = dense_feature_hierarchy(
                    _row_subset(X, finite_rows), min_samples, metric.value(), alpha=config.alpha,
                    algorithm=backend, leaf_size=config.leaf_size, n_jobs=n_jobs,
                    correlation_centered=config.correlation_centered,
                    pairwise_euclidean=metric_name != "minkowski",
                )

        var flat = tree_to_labels(
            tree, config.min_cluster_size,
            cluster_selection_method=config.cluster_selection_method,
            allow_single_cluster=config.allow_single_cluster,
            cluster_selection_epsilon=config.cluster_selection_epsilon,
            max_cluster_size=config.max_cluster_size,
        )
        var warnings = List[FitWarning]()
        if config.copy_input.warn:
            warnings.append(FitWarning(
                "FutureWarning",
                "The default value of `copy` will change from False to True in 1.10."
                " Explicitly set a value for `copy` to silence this warning.",
            ))
        ref heights = tree.distances.value()
        if isinf(heights.item(heights.size - 1)):
            warnings.append(FitWarning(
                "UserWarning",
                "The minimum spanning tree contains edge weights with value infinity. "
                "Potentially, you are missing too many distances in the initial distance "
                "matrix for the given neighborhood size.",
            ))
        if len(outliers) > 0:
            var labels = nm.empty[DType.int64](nm.Shape(X.shape[0]))
            var probabilities = nm.empty[DType.float64](nm.Shape(X.shape[0]))
            for i in range(len(finite_rows)):
                labels.unsafe_set(finite_rows[i], flat.labels.unsafe_get(i))
                probabilities.unsafe_set(finite_rows[i], flat.probabilities.unsafe_get(i))
            for i in range(len(outliers)):
                labels.unsafe_set(outliers[i], Int64(encodings[i]))
                var strength = Float64("nan") if encodings[i] == _MISSING else Float64(0)
                probabilities.unsafe_set(outliers[i], strength)
            flat = FlatClustering(labels^, probabilities^)
            tree = _raw_tree(tree, finite_rows, outliers, X.shape[0])

        var centers = _Centers(None, None)
        if config.store_centers:
            centers = _weighted_centers(
                X, flat, metric, store, config.metric, config.metric_function, config.correlation_centered,
            )
        swap(self.labels_, flat.labels)
        swap(self.probabilities_, flat.probabilities)
        swap(self.centroids_, centers.centroids)
        swap(self.medoids_, centers.medoids)
        self.n_features_in_ = n_features
        self.fit_warnings = warnings^
        self._single_linkage_tree = tree^
        return self

    def fit_predict(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Labels:
        _ = self.fit(X, y)
        return self.labels_.copy()

    def dbscan_clustering(self, cut_distance: Float64, min_cluster_size: Int = 5) raises -> Self.Labels:
        if not self._single_linkage_tree:
            raise not_fitted_error[Self]()
        ref tree = self._single_linkage_tree.value()
        if self.labels_.ndim != 1 or self.labels_.size != tree.n_leaves:
            raise Error("ValueError: labels_ must have one entry per fitted sample")
        var labels = labels_at_cut(tree, cut_distance, min_cluster_size)
        for i in range(labels.size):
            var label = self.labels_.item(i)
            if label < -1:
                labels.unsafe_set(i, label)
        return labels^
