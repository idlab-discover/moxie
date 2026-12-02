"""Dense Kluger biclustering, adapted from scikit-learn (BSD-3-Clause)."""

from std.math import sqrt
from std.utils import Variant
from std.math import log
from numojo import NDArray, Shape, zeros
from moxie.utils.extmath import sum_axis2d
from moxie.utils._random import RandomState, check_random_state
from moxie.cluster._base import Biclusterer
from moxie.cluster._centroid_engine import _at
from moxie.cluster._centroid_selection import count_order
from moxie.cluster._contracts import Labels, validate_input
from moxie.utils.validation import FittedState, not_fitted_error
from moxie.cluster._kmeans import KMeansInit
from moxie.cluster._spectral_bicluster_common import (
    _Membership, _Work, _bicluster_indices, _bicluster_submatrix, _component,
    _fit_centroids, _scale_normalize, _shifted_matrix, _spectral_factors,
    _validate_spectral_params, _working_matrix,
)
from moxie.decomposition._contracts import validate_matrix

comptime BiclusterCount = Variant[Int, Tuple[Int, Int]]


@fieldwise_init
struct SpectralBiclusteringParams(Copyable, Movable):
    var n_clusters: BiclusterCount
    var method: String
    var n_components: Int
    var n_best: Int
    var svd_method: String
    var n_svd_vecs: Optional[Int]
    var mini_batch: Bool
    var init: KMeansInit[DType.float64]
    var n_init: Int
    var random_state: Optional[Int]


def _normalize[dtype: DType](X: NDArray[dtype], method: String) raises -> _Work:
    var normalized = _shifted_matrix(X, 1.0 if method == "log" else 0.0)
    if method == "scale":
        _ = _scale_normalize(normalized)
    elif method == "bistochastic":
        var next = normalized.copy()
        for _ in range(1000):
            _ = _scale_normalize(next)
            var residual: Float64 = 0
            for i in range(next.size):
                var value = next.unsafe_get(i)
                var delta = normalized.unsafe_get(i) - value
                residual += delta * delta
                normalized.unsafe_set(i, value)
            if sqrt(residual) < 1e-5:
                break
    else:
        for i in range(normalized.size):
            normalized.unsafe_set(i, log(normalized.unsafe_get(i)))
        var row_sums = sum_axis2d(normalized, 1)
        var col_sums = sum_axis2d(normalized, 0)
        var rows = normalized.shape[0]
        var cols = normalized.shape[1]
        var total: Float64 = 0
        for r in range(rows):
            total += row_sums.unsafe_get(r)
        var mean = total / Float64(normalized.size)
        for r in range(rows):
            var row_mean = row_sums.unsafe_get(r) / Float64(cols)
            for c in range(cols):
                var index = r * cols + c
                var col_mean = col_sums.unsafe_get(c) / Float64(rows)
                normalized.unsafe_set(
                    index, normalized.unsafe_get(index) - row_mean - col_mean + mean,
                )
    return normalized^


def _cluster(
    data: _Work, clusters: Int, params: SpectralBiclusteringParams,
    mut rng: RandomState, restart_seed: Optional[Int],
) raises -> Tuple[_Work, Labels]:
    if restart_seed:
        # sklearn recreates the generator for each k-means fit with an integer seed.
        var local_rng = RandomState(restart_seed.value())
        return _fit_centroids(data, clusters, params.mini_batch, params.init, params.n_init, local_rng)
    return _fit_centroids(data, clusters, params.mini_batch, params.init, params.n_init, rng)


def _best_vectors(
    vectors: _Work, clusters: Int, params: SpectralBiclusteringParams,
    mut rng: RandomState, restart_seed: Optional[Int],
) raises -> _Work:
    var count = vectors.shape[1]
    var samples = vectors.shape[0]
    var distances = zeros[DType.float64](Shape(count))
    var column = zeros[DType.float64](Shape(samples, 1))
    for j in range(count):
        for i in range(samples):
            column.unsafe_set(i, _at(vectors, i, j))
        var fitted = _cluster(column, clusters, params, rng, restart_seed)
        ref centers = fitted[0]
        ref labels = fitted[1]
        var residual: Float64 = 0
        for i in range(samples):
            var delta = column.unsafe_get(i) - centers.unsafe_get(Int(labels.unsafe_get(i)))
            residual += delta * delta
        distances.unsafe_set(j, sqrt(residual))

    var order = count_order(distances)
    var best = min(params.n_best, count)
    var selected = zeros[DType.float64](Shape(samples, best))
    for i in range(samples):
        for j in range(best):
            selected.unsafe_set(i * best + j, _at(vectors, i, Int(order.unsafe_get(j))))
    return selected^


struct SpectralBiclustering[dtype: DType = DType.float64](Biclusterer, Copyable, Movable):
    """Find the Cartesian product of row and column partitions of a dense matrix."""

    comptime Input = NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime Params = SpectralBiclusteringParams
    comptime Indices = Tuple[Labels, Labels]
    comptime Submatrix = Self.Input

    var params: Self.Params
    var rows_: _Membership
    var columns_: _Membership
    var row_labels_: Labels
    var column_labels_: Labels
    var n_features_in_: Int
    var _state: FittedState

    def __init__(
        out self, var n_clusters: BiclusterCount = 3, *, method: String = "bistochastic",
        n_components: Int = 6, n_best: Int = 3, svd_method: String = "randomized",
        n_svd_vecs: Optional[Int] = None, mini_batch: Bool = False,
        var init: KMeansInit[DType.float64] = KMeansInit[DType.float64](),
        n_init: Int = 10, random_state: Optional[Int] = None,
    ) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        self.params = Self.Params(
            n_clusters^, method, n_components, n_best, svd_method, n_svd_vecs,
            mini_batch, init^, n_init, random_state,
        )
        self.rows_ = zeros[DType.bool](Shape(0, 0))
        self.columns_ = zeros[DType.bool](Shape(0, 0))
        self.row_labels_ = zeros[DType.int64](Shape(0))
        self.column_labels_ = zeros[DType.int64](Shape(0))
        self.n_features_in_ = 0
        self._state = FittedState()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.params = params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *, n_clusters: Optional[BiclusterCount] = None,
        method: Optional[String] = None, n_components: Optional[Int] = None,
        n_best: Optional[Int] = None, svd_method: Optional[String] = None,
        n_svd_vecs: Optional[Optional[Int]] = None, mini_batch: Optional[Bool] = None,
        init: Optional[KMeansInit[DType.float64]] = None, n_init: Optional[Int] = None,
        random_state: Optional[Optional[Int]] = None,
    ) raises -> ref[self] Self:
        if n_clusters:
            self.params.n_clusters = n_clusters.value().copy()
        if method:
            self.params.method = method.value().copy()
        if n_components:
            self.params.n_components = n_components.value()
        if n_best:
            self.params.n_best = n_best.value()
        if svd_method:
            self.params.svd_method = svd_method.value().copy()
        if n_svd_vecs:
            self.params.n_svd_vecs = n_svd_vecs.value()
        if mini_batch:
            self.params.mini_batch = mini_batch.value()
        if init:
            self.params.init = init.value().copy()
        if n_init:
            self.params.n_init = n_init.value()
        if random_state:
            self.params.random_state = random_state.value()
        return self

    def __sklearn_clone__(self) raises -> Self:
        var result = Self()
        result.params = self.params.copy()
        return result^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.is_fitted()

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        var seed = self.params.random_state
        with check_random_state(seed) as rng:
            self._fit(X, rng[], seed)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
        *, mut random_state: RandomState,
    ) raises -> ref[self] Self:
        self._fit(X, random_state, None)
        return self

    def _fit(mut self, X: Self.Input, mut rng: RandomState, restart_seed: Optional[Int]) raises:
        validate_input[Self](X)
        validate_matrix(X)
        var n_rows = X.shape[0]
        var n_cols = X.shape[1]
        var row_clusters: Int
        var col_clusters: Int
        if self.params.n_clusters.isa[Int]():
            row_clusters = self.params.n_clusters[Int]
            col_clusters = row_clusters
        else:
            ref counts = self.params.n_clusters[Tuple[Int, Int]]
            row_clusters = counts[0]
            col_clusters = counts[1]
        if row_clusters < 1 or row_clusters > n_rows or col_clusters < 1 or col_clusters > min(n_rows, n_cols):
            raise Error("ValueError: n_clusters exceeds the supported row or column partition size")

        if row_clusters > Int.MAX // col_clusters // max(n_rows, n_cols):
            raise Error("ValueError: bicluster membership size overflow")

        ref params = self.params
        _validate_spectral_params(params.svd_method, params.n_svd_vecs, params.n_init)
        if params.n_best < 1 or params.n_best > params.n_components:
            raise Error("ValueError: n_best must be positive and <= n_components")
        if params.method != "log" and params.method != "scale" and params.method != "bistochastic":
            raise Error("ValueError: method must be 'bistochastic', 'scale', or 'log'")
        var discard = Int(params.method != "log")
        if params.n_components > Int.MAX - discard:
            raise Error("ValueError: singular component count overflow")

        var normalized = _normalize(X, params.method)
        var requested = params.n_components + discard
        var factors = _spectral_factors(normalized, requested, params.svd_method, params.n_svd_vecs, rng)
        var width = min(requested, factors.singular_values.size) - discard
        if width < 1:
            raise Error("ValueError: biclustering requires at least one usable singular component")
        var left = zeros[DType.float64](Shape(n_rows, width))
        var right = zeros[DType.float64](Shape(n_cols, width))
        var arpack = params.svd_method == "arpack"
        for j in range(width):
            var component = _component(width, discard, j, arpack)
            for i in range(n_rows):
                left.unsafe_set(i * width + j, _at(factors.U, i, component))
            for i in range(n_cols):
                right.unsafe_set(i * width + j, _at(factors.Vt, component, i))

        var best_left = _best_vectors(left, row_clusters, params, rng, restart_seed)
        var best_right = _best_vectors(right, col_clusters, params, rng, restart_seed)
        # sklearn projects the original input, before shifting or normalizing.
        var original = _working_matrix(X)
        var projected_rows = original @ best_right
        var projected_cols = original.T() @ best_left
        var fitted_rows = _cluster(projected_rows, row_clusters, params, rng, restart_seed)
        var fitted_cols = _cluster(projected_cols, col_clusters, params, rng, restart_seed)
        ref row_labels = fitted_rows[1]
        ref col_labels = fitted_cols[1]

        var count = row_clusters * col_clusters
        var row_members = zeros[DType.bool](Shape(count, n_rows))
        var col_members = zeros[DType.bool](Shape(count, n_cols))
        for i in range(count):
            var row_cluster = Int64(i // col_clusters)
            var col_cluster = Int64(i % col_clusters)
            for r in range(n_rows):
                row_members.unsafe_set(i * n_rows + r, row_labels.unsafe_get(r) == row_cluster)
            for c in range(n_cols):
                col_members.unsafe_set(i * n_cols + c, col_labels.unsafe_get(c) == col_cluster)

        self.row_labels_ = row_labels.view()
        self.column_labels_ = col_labels.view()
        self.rows_ = row_members^
        self.columns_ = col_members^
        self.n_features_in_ = n_cols
        self._state.record_fit(n_cols)

    def _require_fitted(self) raises:
        if not self.__sklearn_is_fitted__():
            raise not_fitted_error[Self]()

    def biclusters_(self) raises -> Tuple[_Membership, _Membership]:
        self._require_fitted()
        return (self.rows_.copy(), self.columns_.copy())

    def get_indices(self, i: Int) raises -> Self.Indices:
        self._require_fitted()
        return _bicluster_indices(self.rows_, self.columns_, i)

    def get_shape(self, i: Int) raises -> Tuple[Int, Int]:
        var indices = self.get_indices(i)
        return (indices[0].size, indices[1].size)

    def get_submatrix(self, i: Int, data: Self.Input) raises -> Self.Submatrix:
        validate_matrix(data)
        return _bicluster_submatrix(self.get_indices(i), data)
