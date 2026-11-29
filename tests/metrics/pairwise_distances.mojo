"""Public dense pairwise distance contracts and oracle fixtures."""

from std.math import inf, nan
from std.testing import assert_equal, assert_raises, assert_true

from moxie.metrics import pairwise_distances
from moxie.metrics.pairwise import (
    cosine_distances, euclidean_distances, haversine_distances,
    manhattan_distances, nan_euclidean_distances,
)
from numojo import Item, NDArray, NDArrayStrides, Shape, zeros


def _matrix[dtype: DType](rows: List[List[Float64]]) raises -> NDArray[dtype]:
    var cols = len(rows[0])
    var result = zeros[dtype](Shape(len(rows), cols))
    for i in range(len(rows)):
        for j in range(cols):
            result[Item(i, j)] = Scalar[dtype](rows[i][j])
    return result^


def _emit[dtype: DType](name: String, values: NDArray[dtype]) raises:
    var line = name + " " + String(values.shape[0]) + " " + String(values.shape[1])
    line += " " + String(32 if dtype == DType.float32 else 64)
    for i in range(values.size):
        line += " " + String(values.unsafe_get(i))
    print(line)


def main() raises:
    var X = _matrix[DType.float64]([[0, 0], [1, -2], [3, 5], [-4, 1]])
    var Y = _matrix[DType.int32]([[1, 0], [2, 2], [-1, -3]])
    for metric in [
        "euclidean", "l2", "sqeuclidean", "manhattan", "cityblock", "l1",
        "cosine", "chebyshev", "minkowski",
    ]:
        _emit("cross_" + metric, pairwise_distances(X, Y, metric=metric))
        _emit("self_" + metric, pairwise_distances(X, metric=metric))
    _emit("minkowski_p", pairwise_distances(X, Y, metric="minkowski", p=3.5))
    _emit(
        "minkowski_inf",
        pairwise_distances(X, Y, metric="minkowski", p=inf[DType.float64]()),
    )
    _emit("euclidean_squared", euclidean_distances(X, Y, squared=True))
    _emit("manhattan_named", manhattan_distances(X))
    _emit("manhattan_cross", manhattan_distances(X, Y))
    _emit("cosine_same", cosine_distances(X, X))
    _emit("cosine_copy", cosine_distances(X, X.copy()))
    _emit("cosine_named", cosine_distances(X))
    var geo = _matrix[DType.float32]([[0, 0], [0.3, -1], [1, -0.2]])
    _emit("haversine", haversine_distances(geo))
    _emit("haversine_cross", haversine_distances(geo, X))
    _emit("haversine_dispatch", pairwise_distances(geo, metric="haversine"))

    var f32 = _matrix[DType.float32](
        [[0, 0, 0], [1, 4, -3], [2, -1, 3], [1e-8, 3, -1e-8]]
    )
    var strided = f32.view_with_layout(Shape(4, 2), NDArrayStrides(-3, -2), offset=11)
    _emit("f32_euclidean", euclidean_distances(strided))
    _emit("f32_cosine", cosine_distances(strided, strided.copy()))
    _emit("f32_dispatch", pairwise_distances(strided, metric="cosine"))
    _emit("mixed_cosine", cosine_distances(strided, Y))
    _emit("mixed_euclidean", euclidean_distances(Y, strided))
    var close = _matrix[DType.float64]([[1e10, 1e10], [1e10 + 1, 1e10 - 2]])
    assert_equal(euclidean_distances(close, squared=True)[Item(0, 1)], 5)

    var missing = nan[DType.float64]()
    var incomplete = _matrix[DType.float32]([[missing, missing], [1, missing], [2, 4]])
    _emit("nan", nan_euclidean_distances(incomplete))
    _emit("nan_cross", nan_euclidean_distances(incomplete, geo, squared=True))
    _emit("nan_dispatch", pairwise_distances(incomplete, metric="nan_euclidean"))
    assert_true(incomplete[Item(0, 0)] != incomplete[Item(0, 0)])
    var sentinel = _matrix[DType.float64]([[1, -9], [-9, 4], [2, 7], [-9, -9]])
    _emit("sentinel", nan_euclidean_distances(sentinel, squared=True, missing_values=-9))

    var decimal_sentinel = _matrix[DType.float32]([[0.1, 2], [3, 0.1], [1, 4]])
    _emit("decimal_sentinel", nan_euclidean_distances(decimal_sentinel, missing_values=0.1))

    var precomputed = _matrix[DType.int64]([[2, 3, 1], [4, 2, 0]])
    var reversed = precomputed.view_with_layout(
        Shape(2, 3), NDArrayStrides(-3, -1), offset=5,
    )
    var result = pairwise_distances(reversed, Y, metric="precomputed")
    _emit("precomputed", result)
    result[Item(0, 0)] = 123
    assert_equal(precomputed[Item(1, 2)], 0)

    with assert_raises(contains="ValueError:"):
        _ = pairwise_distances(X, zeros[DType.float64](Shape(2, 3)))
    with assert_raises(contains="ValueError:"):
        _ = pairwise_distances(zeros[DType.float64](Shape(2)))
    with assert_raises(contains="ValueError:"):
        _ = pairwise_distances(zeros[DType.float64](Shape(0, 2)))
    with assert_raises(contains="ValueError:"):
        _ = euclidean_distances(incomplete)
    with assert_raises(contains="ValueError:"):
        _ = nan_euclidean_distances(incomplete, missing_values=-9)
    with assert_raises(contains="ValueError:"):
        _ = nan_euclidean_distances(_matrix[DType.float64]([[inf[DType.float64](), 0]]))
    with assert_raises(contains="ValueError:"):
        _ = haversine_distances(f32)
    with assert_raises(contains="ValueError:"):
        _ = pairwise_distances(X, metric="minkowski", p=0.0)
    with assert_raises(contains="ValueError:"):
        _ = pairwise_distances(X, metric="euclidean", p=2.0)
    with assert_raises(contains="ValueError:"):
        _ = pairwise_distances(X, metric="manhattan", squared=True)
    with assert_raises(contains="ValueError:"):
        _ = pairwise_distances(X, metric="cosine", missing_values=0.0)
    with assert_raises(contains="ValueError:"):
        _ = pairwise_distances(precomputed, metric="precomputed")
    with assert_raises(contains="ValueError:"):
        _ = pairwise_distances(X, metric="precomputed")
    with assert_raises(contains="ValueError:"):
        _ = pairwise_distances(
            _matrix[DType.float64]([[0, -1], [1, 0]]), metric="precomputed",
        )
    with assert_raises(contains="ValueError:"):
        _ = pairwise_distances(X, metric="invalid")
    print("error_checks", 15)
