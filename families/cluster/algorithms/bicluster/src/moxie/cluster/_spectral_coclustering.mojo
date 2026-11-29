"""Dense Dhillon co-clustering, adapted from scikit-learn (BSD-3-Clause)."""

from std.math import isfinite, sqrt
from numojo import NDArray, Shape, zeros
from moxie._dense import sum_axis2d
from moxie._random import RandomState, check_random_state
from moxie.cluster._base import Biclusterer
from moxie.cluster._centroid_engine import _at
from moxie.cluster._contracts import Labels
from moxie.cluster._kmeans import KMeans, KMeansInit
from moxie.cluster._mini_batch_kmeans import MiniBatchKMeans
from moxie.decomposition._contracts import validate_matrix
from moxie.decomposition._svd_engine import golub_kahan_svd, randomized_svd

comptime _Work = NDArray[DType.float64]
comptime _Membership = NDArray[DType.bool]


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
    if params.n_init < 1:
        raise Error("ValueError: n_init must be positive")
    if params.svd_method != "randomized" and params.svd_method != "arpack":
        raise Error("ValueError: svd_method must be 'randomized' or 'arpack'")
    if params.n_svd_vecs.or_else(0) < 0:
        raise Error("ValueError: n_svd_vecs must be nonnegative")

    # Dhillon's multipartition algorithm takes ceil(log2(k)) nontrivial vectors.
    var rank = 1
    var remaining = params.n_clusters - 1
    while remaining > 0:
        rank += 1
        remaining >>= 1
    var min_dim = min(rows, cols)
    if min_dim < 2 or rank == 1:
        raise Error("ValueError: co-clustering requires a nontrivial singular component")
    var arpack = params.svd_method == "arpack"
    if arpack:
        if rank >= min_dim:
            raise Error("ValueError: arpack requires k < min(X.shape)")
        if params.n_svd_vecs:
            var ncv = params.n_svd_vecs.value()
            if ncv <= rank or ncv >= min_dim:
                raise Error("ValueError: arpack requires k < n_svd_vecs < min(X.shape)")

    var minimum: Float64 = 0
    for i in range(rows):
        for j in range(cols):
            minimum = min(minimum, Float64(_at(X, i, j)))
    var normalized = zeros[DType.float64](Shape(rows, cols))
    for i in range(rows):
        for j in range(cols):
            normalized.unsafe_set(i * cols + j, Float64(_at(X, i, j)) - minimum)
    var row_scales = sum_axis2d(normalized, 1)
    var col_scales = sum_axis2d(normalized, 0)
    for i in range(rows):
        var total = row_scales.unsafe_get(i)
        if total <= 0 or not isfinite(total):
            raise Error("ValueError: co-clustering requires finite positive row sums")
        row_scales.unsafe_set(i, 1 / sqrt(total))
    for j in range(cols):
        var total = col_scales.unsafe_get(j)
        if total <= 0 or not isfinite(total):
            raise Error("ValueError: co-clustering requires finite positive column sums")
        col_scales.unsafe_set(j, 1 / sqrt(total))
    for i in range(rows):
        for j in range(cols):
            var index = i * cols + j
            normalized.unsafe_set(
                index, row_scales.unsafe_get(i) * normalized.unsafe_get(index)
                * col_scales.unsafe_get(j),
            )

    var factors = (
        golub_kahan_svd(normalized) if arpack else randomized_svd(
            normalized, rank, rng, n_oversamples=params.n_svd_vecs.or_else(10),
        )
    )
    var width = min(rank, factors.singular_values.shape[0]) - 1
    var embedding = zeros[DType.float64](Shape(rows + cols, width))
    # SciPy svds returns the selected singular vectors in ascending order.
    # sklearn drops its first vector in both solver paths.
    for i in range(rows):
        for j in range(width):
            var component = width - 1 - j if arpack else j + 1
            embedding.unsafe_set(
                i * width + j, row_scales.unsafe_get(i) * _at(factors.U, i, component),
            )
    for i in range(cols):
        for j in range(width):
            var component = width - 1 - j if arpack else j + 1
            embedding.unsafe_set(
                (rows + i) * width + j,
                col_scales.unsafe_get(i) * _at(factors.Vt, component, i),
            )
    return embedding^


def _assign(
    embedding: _Work, params: SpectralCoclusteringParams, mut rng: RandomState,
) raises -> Labels:
    if params.mini_batch:
        var model = MiniBatchKMeans(
            params.n_clusters, init=params.init.copy(), n_init=params.n_init,
        )
        _ = model.fit(embedding, random_state=rng)
        return model.labels_.view()
    var model = KMeans(params.n_clusters, init=params.init.copy(), n_init=params.n_init)
    _ = model.fit(embedding, random_state=rng)
    return model.labels_.view()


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


def _indices(members: _Membership, cluster: Int) raises -> Labels:
    var count = 0
    for i in range(members.shape[1]):
        count += Int(Bool(_at(members, cluster, i)))
    var indices = zeros[DType.int64](Shape(count))
    var position = 0
    for i in range(members.shape[1]):
        if _at(members, cluster, i):
            indices.unsafe_set(position, Int64(i))
            position += 1
    return indices^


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
        return self.n_features_in_ != 0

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

    def _require_fitted(self) raises:
        if not self.__sklearn_is_fitted__():
            raise Error("NotFittedError: call fit before reading biclusters")

    def biclusters_(self) raises -> Tuple[_Membership, _Membership]:
        self._require_fitted()
        return (self.rows_.copy(), self.columns_.copy())

    def get_indices(self, i: Int) raises -> Self.Indices:
        self._require_fitted()
        var count = self.rows_.shape[0]
        var index = i + count if i < 0 else i
        if index < 0 or index >= count:
            raise Error("IndexError: bicluster index out of bounds")
        return (_indices(self.rows_, index), _indices(self.columns_, index))

    def get_shape(self, i: Int) raises -> Tuple[Int, Int]:
        var indices = self.get_indices(i)
        return (indices[0].size, indices[1].size)

    def get_submatrix(self, i: Int, data: Self.Input) raises -> Self.Submatrix:
        validate_matrix(data)
        var indices = self.get_indices(i)
        ref rows = indices[0]
        ref cols = indices[1]
        if (rows.size > 0 and Int(rows.unsafe_get(rows.size - 1)) >= data.shape[0]) or (
            cols.size > 0 and Int(cols.unsafe_get(cols.size - 1)) >= data.shape[1]
        ):
            raise Error("IndexError: bicluster indices exceed the supplied matrix")
        var result = zeros[Self.dtype](Shape(rows.size, cols.size))
        for r in range(rows.size):
            for c in range(cols.size):
                result.unsafe_set(
                    r * cols.size + c, _at(data, Int(rows.unsafe_get(r)), Int(cols.unsafe_get(c))),
                )
        return result^
