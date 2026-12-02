"""Native dense silhouette contracts and oracle fixtures."""

from std.math import inf, nan
from std.testing import assert_equal, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.utils._random import RandomState, seed_global_random_state
from moxie.metrics import silhouette_score
from moxie.metrics.cluster import silhouette_samples
from numojo import Item, NDArray, NDArrayStrides, Shape, zeros


def _report[dtype: DType](
    name: String, X: NDArray[dtype], labels: Some[Movable],
    metric: String = "euclidean", p: Optional[Float64] = None,
) raises:
    var scores = silhouette_samples(X, labels, metric=metric, p=p)
    assert_equal(scores.ndim, 1)
    assert_equal(scores.shape[0], X.shape[0])
    var line = name + " " + String(silhouette_score(X, labels, metric=metric, p=p))
    for row in range(scores.size):
        line += " " + String(scores[Item(row)])
    print(line)


def _reject[dtype: DType](
    X: NDArray[dtype], labels: Some[Movable],
    metric: String = "euclidean", sample_size: Optional[Int] = None,
    random_state: Optional[Int] = None, p: Optional[Float64] = None,
) raises:
    with assert_raises(contains="ValueError:"):
        _ = silhouette_score(
            X, labels, metric=metric, sample_size=sample_size,
            random_state=random_state, p=p,
        )


def _matrix[dtype: DType](values: List[List[Int]]) raises -> NDArray[dtype]:
    var result = zeros[dtype](Shape(len(values), len(values[0])))
    for row in range(result.shape[0]):
        for column in range(result.shape[1]):
            result[Item(row, column)] = Scalar[dtype](values[row][column])
    return result^


def _test_callable(X: NDArray[DType.float32], labels: NDArray[DType.float32]) raises:
    var weight: Float64 = 2.5

    def distance(
        A: NDArray[DType.float32], B: NDArray[DType.float32], i: Int, j: Int,
    ) raises {imm weight} -> Float64:
        assert_equal(A.shape[0], 8)
        assert_equal(B.shape[0], 8)
        return (
            weight * abs(Float64(A[Item(i, 0)]) - Float64(B[Item(j, 0)]))
            + abs(Float64(A[Item(i, 1)]) - Float64(B[Item(j, 1)])) + 0.25
        )

    var values = silhouette_samples(X, labels, metric=distance)
    assert_equal(values.ndim, 1)
    assert_equal(values.size, labels.size)
    var line = "callback " + String(silhouette_score(X, labels, metric=distance))
    for row in range(values.size):
        line += " " + String(values[Item(row)])
    print(line)
    print("callback_seeded", silhouette_score(
        X, labels, metric=distance, sample_size=5, random_state=42,
    ))

    var stream = RandomState(42)
    assert_equal(
        silhouette_score(X, labels, metric=distance, random_state=stream),
        silhouette_score(X, labels, metric=distance),
    )
    print("callback_borrowed",
        silhouette_score(X, labels, metric=distance, sample_size=5, random_state=stream),
        silhouette_score(X, labels, metric=distance, sample_size=5, random_state=stream))

    def fail(
        A: NDArray[DType.float32], B: NDArray[DType.float32], i: Int, j: Int,
    ) raises -> Float64:
        raise Error("custom silhouette error")

    with assert_raises(contains="custom silhouette error"):
        _ = silhouette_samples(X, labels, metric=fail)
    with assert_raises(contains="ValueError:"):
        _ = silhouette_score(X, labels, metric=fail, sample_size=2, random_state=42)
    print("callback_errors", 2)


def main() raises:
    var labels: List[Int] = [0, 0, 1, 1, 2, 2, 0, 1]
    var X = _matrix[DType.float64](
        [[0, 0], [0, 1], [5, 4], [5, 5], [-4, 4], [-4, 5], [1, 0], [2, 0]]
    )
    for metric in [
        "euclidean", "l2", "sqeuclidean", "manhattan", "cityblock", "l1",
        "cosine", "minkowski", "chebyshev",
    ]:
        _report(metric, X, labels, metric)
    _report("minkowski_p3", X, labels, "minkowski", 3.0)

    var distance = zeros[DType.int64](Shape(8, 8))
    for i in range(8):
        for j in range(8):
            var dx = Int64(X[Item(i, 0)] - X[Item(j, 0)])
            var dy = Int64(X[Item(i, 1)] - X[Item(j, 1)])
            distance[Item(i, j)] = dx * dx + dy * dy
    _report("precomputed", distance, labels, "precomputed")
    _report("precomputed_reversed",
        distance.view_with_layout(Shape(8, 8), NDArrayStrides(-8, -1), offset=63),
        List[Int]([1, 0, 2, 2, 1, 1, 0, 0]), "precomputed")
    print("seeded", silhouette_score(X, labels, sample_size=5, random_state=42))
    print("two_clusters", silhouette_score(X, labels, sample_size=4, random_state=0))
    print("oversize", silhouette_score(X, labels, sample_size=11, random_state=42))
    print("sampled_precomputed", silhouette_score(
        distance, labels, metric="precomputed", sample_size=5, random_state=42,
    ))

    var stream = RandomState(42)
    var unsampled = silhouette_score(X, labels, random_state=stream)
    assert_equal(unsampled, silhouette_score(X, labels))
    print("borrowed",
        silhouette_score(X, labels, sample_size=5, random_state=stream),
        silhouette_score(X, labels, sample_size=5, random_state=stream))
    seed_global_random_state(42)
    print("global", silhouette_score(X, labels, sample_size=5))

    var backing = zeros[DType.float32](Shape(16, 4))
    var target = zeros[DType.float32](Shape(16))
    for row in range(8):
        backing[Item(2 * row + 1, 2)] = Float32(X[Item(row, 0)])
        backing[Item(2 * row + 1, 0)] = Float32(X[Item(row, 1)])
        target[Item(2 * row)] = Float32(labels[row]) - 0.5
    var reversed = backing.view_with_layout(Shape(8, 2), NDArrayStrides(-8, -2), offset=62)
    var reversed_labels = target.view_with_layout(Shape(8), NDArrayStrides(-2), offset=14)
    _test_callable(reversed, reversed_labels)
    _report("float32_strided", reversed, reversed_labels)
    _report("float32_cosine", reversed, reversed_labels, "cosine")
    _report("constant", zeros[DType.float64](Shape(4, 2)), List[Int]([0, 0, 1, 1]))
    var singletons = _matrix[DType.int64]([[0], [1], [2]])
    _report("singletons", singletons, StringTarget(List[String](["é", "é", "a"])))
    var asymmetric = _matrix[DType.float32](
        [[0, 1, 2], [2, 0, 3], [4, 0, 0]]
    )
    asymmetric[Item(1, 1)] = 1e-6
    _report("float32_diagonal", asymmetric, List[Int]([0, 0, 1]), "precomputed")
    var perturbed = asymmetric.astype[DType.float64]()
    perturbed[Item(1, 1)] = 1e-15
    _report("float64_diagonal", perturbed, List[Int]([0, 0, 1]), "precomputed")

    _reject(X, List[Int]([0, 0, 0, 0, 0, 0, 0, 0]))
    _reject(X, List[Int](range(8)))
    _reject(X, List[Int]([0, 1]))
    _reject(X, labels, sample_size=0)
    _reject(X, labels, sample_size=2, random_state=42)
    _reject(X, labels, random_state=-1)
    _reject(X, labels, metric="invalid")
    _reject(X, labels, metric="infinity")
    _reject(X, labels, metric="precomputed")
    var bad = distance.copy()
    bad[Item(0, 0)] = 1
    _reject(bad, labels, metric="precomputed")
    bad[Item(0, 0)] = 0
    bad[Item(0, 1)] = -1
    _reject(bad, labels, metric="precomputed")
    asymmetric[Item(1, 1)] = 0.001
    _reject(asymmetric, List[Int]([0, 0, 1]), metric="precomputed")
    perturbed[Item(1, 1)] = 1e-12
    _reject(perturbed, List[Int]([0, 0, 1]), metric="precomputed")
    var nonfinite = X.copy()
    nonfinite[Item(1, 0)] = nan[DType.float64]()
    _reject(nonfinite, labels)
    nonfinite[Item(1, 0)] = inf[DType.float64]()
    _reject(nonfinite, labels)
    _reject(zeros[DType.float64](Shape(8)), labels)
    _reject(zeros[DType.float64](Shape(8, 0)), labels)
    _reject(X, zeros[DType.int64](Shape(8, 1)))
    _reject(X, labels, metric="minkowski", p=0.0)
    _reject(X, labels, p=3.0)
    print("error_checks", 20)
