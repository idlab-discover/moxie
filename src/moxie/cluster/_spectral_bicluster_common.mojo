"""Shared dense spectral bicluster steps adapted from scikit-learn (BSD-3-Clause)."""

from std.math import isfinite, sqrt
from numojo import NDArray, Shape, zeros
from moxie.utils.extmath import sum_axis2d
from moxie.utils._random import RandomState
from moxie.cluster._centroid_engine import _at
from moxie.cluster._contracts import Labels
from moxie.cluster._kmeans import KMeans, KMeansInit
from moxie.cluster._mini_batch_kmeans import MiniBatchKMeans
from moxie.decomposition._svd_engine import SVDResult, golub_kahan_svd, randomized_svd

comptime _Work = NDArray[DType.float64]
comptime _Membership = NDArray[DType.bool]


def _shifted_matrix[dtype: DType](X: NDArray[dtype], floor: Float64) raises -> _Work:
    var rows = X.shape[0]
    var cols = X.shape[1]
    var minimum = floor
    for i in range(rows):
        for j in range(cols):
            minimum = min(minimum, Float64(_at(X, i, j)))
    return _working_matrix(X, floor - minimum)


def _working_matrix[dtype: DType](X: NDArray[dtype], shift: Float64 = 0) raises -> _Work:
    var rows = X.shape[0]
    var cols = X.shape[1]
    var normalized = zeros[DType.float64](Shape(rows, cols))
    for i in range(rows):
        for j in range(cols):
            normalized.unsafe_set(i * cols + j, Float64(_at(X, i, j)) + shift)
    return normalized^


def _scale_normalize(mut normalized: _Work) raises -> Tuple[_Work, _Work]:
    var rows = normalized.shape[0]
    var cols = normalized.shape[1]
    var row_scales = sum_axis2d(normalized, 1)
    var col_scales = sum_axis2d(normalized, 0)
    for i in range(rows):
        var total = row_scales.unsafe_get(i)
        if total <= 0 or not isfinite(total):
            raise Error("ValueError: spectral biclustering requires finite positive row sums")
        row_scales.unsafe_set(i, 1 / sqrt(total))
    for j in range(cols):
        var total = col_scales.unsafe_get(j)
        if total <= 0 or not isfinite(total):
            raise Error("ValueError: spectral biclustering requires finite positive column sums")
        col_scales.unsafe_set(j, 1 / sqrt(total))
    for i in range(rows):
        for j in range(cols):
            var index = i * cols + j
            normalized.unsafe_set(
                index, row_scales.unsafe_get(i) * normalized.unsafe_get(index)
                * col_scales.unsafe_get(j),
            )
    return (row_scales^, col_scales^)


def _validate_spectral_params(svd_method: String, n_svd_vecs: Optional[Int], n_init: Int) raises:
    if n_init < 1:
        raise Error("ValueError: n_init must be positive")
    if svd_method != "randomized" and svd_method != "arpack":
        raise Error("ValueError: svd_method must be 'randomized' or 'arpack'")
    if n_svd_vecs.or_else(0) < 0:
        raise Error("ValueError: n_svd_vecs must be nonnegative")


def _spectral_factors(
    normalized: _Work, rank: Int, svd_method: String, n_svd_vecs: Optional[Int],
    mut rng: RandomState,
) raises -> SVDResult[DType.float64]:
    var min_dim = min(normalized.shape[0], normalized.shape[1])
    var arpack = svd_method == "arpack"
    if arpack:
        if rank >= min_dim:
            raise Error("ValueError: arpack requires k < min(X.shape)")
        if n_svd_vecs:
            var ncv = n_svd_vecs.value()
            if ncv <= rank or ncv >= min_dim:
                raise Error("ValueError: arpack requires k < n_svd_vecs < min(X.shape)")
        return golub_kahan_svd(normalized)
    return randomized_svd(normalized, rank, rng, n_oversamples=n_svd_vecs.or_else(10))


def _component(width: Int, discard: Int, index: Int, arpack: Bool) -> Int:
    # SciPy svds returns selected vectors in ascending order. The reference
    # discards the first selected vector for both solvers.
    return width - 1 - index if arpack else index + discard


def _fit_centroids(
    embedding: _Work, clusters: Int, mini_batch: Bool, init: KMeansInit[DType.float64],
    n_init: Int, mut rng: RandomState,
) raises -> Tuple[_Work, Labels]:
    if mini_batch:
        var model = MiniBatchKMeans(
            clusters, init=init.copy(), n_init=n_init,
        )
        _ = model.fit(embedding, random_state=rng)
        return (model.cluster_centers_.view(), model.labels_.view())
    var model = KMeans(clusters, init=init.copy(), n_init=n_init)
    _ = model.fit(embedding, random_state=rng)
    return (model.cluster_centers_.view(), model.labels_.view())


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


def _bicluster_indices(rows: _Membership, cols: _Membership, i: Int) raises -> Tuple[Labels, Labels]:
    var count = rows.shape[0]
    var index = i + count if i < 0 else i
    if index < 0 or index >= count:
        raise Error("IndexError: bicluster index out of bounds")
    return (_indices(rows, index), _indices(cols, index))


def _bicluster_submatrix[dtype: DType](
    indices: Tuple[Labels, Labels], data: NDArray[dtype],
) raises -> NDArray[dtype]:
    ref rows = indices[0]
    ref cols = indices[1]
    if (rows.size > 0 and Int(rows.unsafe_get(rows.size - 1)) >= data.shape[0]) or (
        cols.size > 0 and Int(cols.unsafe_get(cols.size - 1)) >= data.shape[1]
    ):
        raise Error("IndexError: bicluster indices exceed the supplied matrix")
    var result = zeros[dtype](Shape(rows.size, cols.size))
    for r in range(rows.size):
        for c in range(cols.size):
            result.unsafe_set(
                r * cols.size + c, _at(data, Int(rows.unsafe_get(r)), Int(cols.unsafe_get(c))),
            )
    return result^
