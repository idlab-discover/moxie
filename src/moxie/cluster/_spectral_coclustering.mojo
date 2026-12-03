"""Dense Dhillon co-clustering, adapted from scikit-learn (BSD-3-Clause)."""

from numojo import NDArray, Shape, zeros
from moxie.utils._random import RandomState, check_random_state
from moxie.cluster._base import Biclusterer
from moxie.cluster._centroid_engine import _at
from moxie.cluster._contracts import Labels, validate_input
from moxie.utils.validation import FittedState, not_fitted_error
from moxie.cluster._kmeans import KMeansInit
from moxie.cluster._spectral_bicluster_common import (
    _Membership, _Work, _bicluster_indices, _bicluster_submatrix, _component,
    _fit_centroids, _scale_normalize, _shifted_matrix, _spectral_factors,
    _validate_spectral_params,
)
from moxie.decomposition._contracts import validate_matrix


@fieldwise_init
struct SpectralCoclusteringParams(Copyable, Movable):
    var n_clusters: Int
    var svd_method: String
    var n_svd_vecs: Optional[Int]
    var mini_batch: Bool
    var init: KMeansInit[DType.float64]
    var n_init: Int
    var random_state: Optional[Int]


def _embedding[dtype: DType](
    X: NDArray[dtype], params: SpectralCoclusteringParams, mut rng: RandomState,
) raises -> _Work:
    validate_matrix(X)
    var rows = X.shape[0]
    var cols = X.shape[1]
    if params.n_clusters < 1 or params.n_clusters > rows:
        raise Error("ValueError: n_clusters must be between 1 and the number of rows")
    _validate_spectral_params(params.svd_method, params.n_svd_vecs, params.n_init)

    # Dhillon's multipartition algorithm takes ceil(log2(k)) nontrivial vectors.
    var rank = 1
    var remaining = params.n_clusters - 1
    while remaining > 0:
        rank += 1
        remaining >>= 1
    var min_dim = min(rows, cols)
    if min_dim < 2 or rank == 1:
        raise Error("ValueError: co-clustering requires a nontrivial singular component")
    var normalized = _shifted_matrix(X, 0)
    var scales = _scale_normalize(normalized)
    ref row_scales = scales[0]
    ref col_scales = scales[1]
    var factors = _spectral_factors(normalized, rank, params.svd_method, params.n_svd_vecs, rng)
    var arpack = params.svd_method == "arpack"
    var width = min(rank, factors.singular_values.shape[0]) - 1
    var embedding = zeros[DType.float64](Shape(rows + cols, width))
    for i in range(rows):
        for j in range(width):
            var component = _component(width, 1, j, arpack)
            embedding.unsafe_set(
                i * width + j, row_scales.unsafe_get(i) * _at(factors.U, i, component),
            )
    for i in range(cols):
        for j in range(width):
            var component = _component(width, 1, j, arpack)
            embedding.unsafe_set(
                (rows + i) * width + j,
                col_scales.unsafe_get(i) * _at(factors.Vt, component, i),
            )
    return embedding^


def _assign(
    embedding: _Work, params: SpectralCoclusteringParams, mut rng: RandomState,
) raises -> Labels:
    var result = _fit_centroids(
        embedding, params.n_clusters, params.mini_batch, params.init, params.n_init, rng,
    )
    return result[1].view()


@fieldwise_init
struct _Partition(Movable):
    var labels: Labels
    var members: _Membership


def _memberships(labels: Labels, start: Int, count: Int, clusters: Int) raises -> _Partition:
    var partition = zeros[DType.int64](Shape(count))
    var members = zeros[DType.bool](Shape(clusters, count))
    for i in range(count):
        var label = labels.unsafe_get(start + i)
        partition.unsafe_set(i, label)
        members.unsafe_set(Int(label) * count + i, True)
    return _Partition(partition^, members^)


struct SpectralCoclustering[dtype: DType = DType.float64](Biclusterer, Copyable, Movable):
    comptime Input = NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime Params = SpectralCoclusteringParams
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
        out self, n_clusters: Int = 3, *, svd_method: String = "randomized",
        n_svd_vecs: Optional[Int] = None, mini_batch: Bool = False,
        var init: KMeansInit[DType.float64] = KMeansInit[DType.float64](),
        n_init: Int = 10, random_state: Optional[Int] = None,
    ) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        self.params = Self.Params(
            n_clusters, svd_method, n_svd_vecs, mini_batch, init^, n_init, random_state,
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
        ref[origin] self, *, n_clusters: Optional[Int] = None, svd_method: Optional[String] = None,
        n_svd_vecs: Optional[Optional[Int]] = None, mini_batch: Optional[Bool] = None,
        init: Optional[KMeansInit[DType.float64]] = None, n_init: Optional[Int] = None,
        random_state: Optional[Optional[Int]] = None,
    ) raises -> ref[self] Self:
        if n_clusters:
            self.params.n_clusters = n_clusters.value()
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
        var embedding = _embedding(X, self.params, rng)
        var labels: Labels
        if restart_seed:
            # sklearn recreates the generator at each stage for an integer seed.
            var assignment_rng = RandomState(restart_seed.value())
            labels = _assign(embedding, self.params, assignment_rng)
        else:
            labels = _assign(embedding, self.params, rng)
        var rows = _memberships(labels, 0, X.shape[0], self.params.n_clusters)
        var cols = _memberships(labels, X.shape[0], X.shape[1], self.params.n_clusters)
        self.row_labels_ = rows.labels.view()
        self.rows_ = rows.members.view()
        self.column_labels_ = cols.labels.view()
        self.columns_ = cols.members.view()
        self.n_features_in_ = X.shape[1]
        self._state.record_fit(X.shape[1])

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
        var indices = self.get_indices(i)
        return _bicluster_submatrix(indices, data)
