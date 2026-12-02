"""Native contracts and oracle fixtures for dense centroid-based scores."""

from std.math import inf, nan
from std.testing import assert_true

from moxie.utils.multiclass import StringTarget
from moxie.metrics import calinski_harabasz_score
from moxie.metrics.cluster import davies_bouldin_score
from numojo import Item, NDArray, NDArrayStrides, Shape, zeros


def _scores[
    dtype: DType
](name: String, X: NDArray[dtype], labels: Some[Movable]) raises:
    var ch: Float64 = calinski_harabasz_score(X, labels)
    var db: Float64 = davies_bouldin_score(X, labels)
    print(name, ch, db)


def _reject[
    dtype: DType, //, metric: Int
](X: NDArray[dtype], labels: Some[Movable]) raises:
    try:
        comptime if metric == 0:
            _ = calinski_harabasz_score(X, labels)
        else:
            _ = davies_bouldin_score(X, labels)
    except error:
        assert_true(String(error).startswith("ValueError:"))
        return
    raise Error("invalid centroid score inputs accepted")


def _features[dtype: DType](values: List[Float64]) raises -> NDArray[dtype]:
    var X = zeros[dtype](Shape(len(values) // 2, 2))
    for row in range(X.shape[0]):
        for col in range(2):
            X[Item(row, col)] = values[2 * row + col].cast[dtype]()
    return X^


def main() raises:
    var labels: List[Int] = [0, 0, 1, 2]
    var X = _features[DType.int64]([0.0, 0.0, 2.0, 2.0, 3.0, 3.0, 5.0, 5.0])
    _scores("singletons", X, labels)

    var y: List[Int] = [0, 0, 1, 1, 2, 2, 3, 3]
    var grid = _features[DType.float64](
        [
            0.0,
            0.0,
            1.0,
            1.0,
            3.0,
            3.0,
            4.0,
            4.0,
            0.0,
            4.0,
            1.0,
            3.0,
            3.0,
            1.0,
            4.0,
            0.0,
        ]
    )
    _scores("four_groups", grid, y)
    var constant = _features[DType.float64](
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    )
    var pairs: List[Int] = [0, 0, 1, 1]
    _scores("constant", constant, pairs)
    var overlap = _features[DType.float64](
        [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0]
    )
    _scores("overlapping", overlap, pairs)

    var duplicate = _features[DType.float64](
        [-1.0, 0.0, 1.0, 0.0, -2.0, 0.0, 2.0, 0.0, 8.0, 0.0, 10.0, 0.0]
    )
    var names: List[String] = ["red", "red", "blue", "blue", "é", "é"]
    _scores("duplicate_centroids", duplicate, StringTarget(names))
    var near = _features[DType.float64](
        [-1.0, 0.0, 1.0, 0.0, -1.0, 5e-9, 1.0, 5e-9]
    )
    _scores("near_centroids", near, pairs)
    var tight = _features[DType.float64](
        [-1e-9, 0.0, 1e-9, 0.0, -1e-9, 1.0, 1e-9, 1.0]
    )
    _scores("near_zero_scatter", tight, pairs)

    var backing = zeros[DType.float32](Shape(12, 4))
    var float_labels = zeros[DType.float64](Shape(12))
    for row in range(6):
        backing[Item(2 * row + 1, 2)] = Float32(row) * 0.7 - 2.0
        backing[Item(2 * row + 1, 0)] = Float32((row * row) % 5) / 3.0
        float_labels[Item(2 * row)] = Float64(row // 2) - 0.5
    var strided = backing.view_with_layout(
        Shape(6, 2), NDArrayStrides(-8, -2), offset=46
    )
    var strided_labels = float_labels.view_with_layout(
        Shape(6), NDArrayStrides(-2), offset=10
    )
    _scores("float32_strided", strided, strided_labels)

    var malformed = zeros[DType.float64](Shape(4))
    var no_rows = zeros[DType.float64](Shape(0, 2))
    var no_features = zeros[DType.float64](Shape(4, 0))
    var column_labels = zeros[DType.int64](Shape(4, 1))
    var missing = X.astype[DType.float64]()
    missing[Item(1, 1)] = nan[DType.float64]()
    var infinite = X.astype[DType.float64]()
    infinite[Item(0, 0)] = inf[DType.float64]()
    var nonfinite_labels = zeros[DType.float64](Shape(4))
    for row in range(len(labels)):
        column_labels[Item(row, 0)] = Int64(labels[row])
        nonfinite_labels[Item(row)] = Float64(labels[row])
    nonfinite_labels[Item(0)] = nan[DType.float64]()
    comptime for metric in range(2):
        _reject[metric](X, List[Int]([0, 0, 0, 0]))
        _reject[metric](X, List[Int]([0, 1, 2, 3]))
        _reject[metric](X, List[Int]([0, 1, 2]))
        _reject[metric](malformed, labels)
        _reject[metric](no_rows, List[Int]())
        _reject[metric](no_features, labels)
        _reject[metric](missing, labels)
        _reject[metric](infinite, labels)
        _reject[metric](X, nonfinite_labels)
        _reject[metric](X, column_labels)
    print("error_checks", 20)
