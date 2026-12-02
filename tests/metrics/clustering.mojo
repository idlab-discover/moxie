"""Native contracts and oracle fixtures for clustering pair counts."""

from std.math import inf, nan
from std.testing import assert_equal, assert_true

from moxie.utils.multiclass import StringTarget
from moxie.metrics import adjusted_rand_score, fowlkes_mallows_score
from moxie.metrics import pair_confusion_matrix, rand_score
from moxie.metrics.cluster import contingency_matrix
from numojo import Item, NDArray, NDArrayStrides, Shape, zeros

comptime Labels = NDArray[DType.int64]


def _scores(
    name: String, truth: Some[Movable], prediction: Some[Movable]
) raises:
    var pairs: Labels = pair_confusion_matrix(truth, prediction)
    assert_equal(pairs.ndim, 2)
    assert_equal(pairs.shape[0], 2)
    assert_equal(pairs.shape[1], 2)
    print(
        name,
        pairs[Item(0, 0)],
        pairs[Item(0, 1)],
        pairs[Item(1, 0)],
        pairs[Item(1, 1)],
        rand_score(truth, prediction),
        adjusted_rand_score(truth, prediction),
        fowlkes_mallows_score(truth, prediction),
    )


def _reject[
    metric: Int
](truth: Some[Movable], prediction: Some[Movable]) raises:
    try:
        comptime if metric == 0:
            _ = pair_confusion_matrix(truth, prediction)
        elif metric == 1:
            _ = rand_score(truth, prediction)
        elif metric == 2:
            _ = adjusted_rand_score(truth, prediction)
        elif metric == 3:
            _ = fowlkes_mallows_score(truth, prediction)
        else:
            _ = contingency_matrix(truth, prediction)
    except error:
        assert_true(String(error).startswith("ValueError:"))
        return
    raise Error("invalid clustering inputs accepted")


def _reject_eps(labels: List[Int], eps: Float64) raises:
    try:
        _ = contingency_matrix(labels, labels, eps=eps)
    except error:
        assert_true(String(error).startswith("ValueError:"))
        return
    raise Error("invalid eps accepted")


def main() raises:
    var truth: List[Int] = [0, 0, 1, 2]
    var prediction: List[Int] = [0, 0, 1, 1]
    var distinct: List[Int] = [40, 30, 20, 10]
    var joined: List[Int] = [9, 9, 9, 9]
    var single: List[Int] = [-2]
    var empty = List[Int]()
    _scores("merge", truth, prediction)
    _scores("split", prediction, truth)
    _scores("separate", distinct, distinct)
    _scores("joined", joined, joined)
    _scores("opposite", joined, distinct)
    _scores("negative_ari", List[Int]([0, 0, 1, 1]), List[Int]([0, 1, 0, 1]))
    _scores("single", single, single)
    _scores("empty", empty, empty)

    var names: List[String] = ["z", "a", "z", "é"]
    var clusters: List[Int] = [17, -3, -3, -3]
    _scores("mixed", names, clusters)
    _scores("string_target", StringTarget(names), StringTarget(names))
    var counts: Labels = contingency_matrix(names, clusters)
    assert_equal(counts.ndim, 2)
    assert_equal(counts.shape[0], 3)
    assert_equal(counts.shape[1], 2)
    var shifted: NDArray[DType.float64] = contingency_matrix(
        names, clusters, eps=0.125
    )
    assert_equal(shifted.ndim, 2)
    assert_equal(shifted.shape[0], 3)
    assert_equal(shifted.shape[1], 2)
    for i in range(3):
        print("counts_" + String(i), counts[Item(i, 0)], counts[Item(i, 1)])
        print("shifted_" + String(i), shifted[Item(i, 0)], shifted[Item(i, 1)])
    var empty_counts = contingency_matrix(empty, empty)
    assert_equal(empty_counts.ndim, 2)
    print("empty_counts", empty_counts.shape[0], empty_counts.shape[1])
    var empty_shifted = contingency_matrix(empty, empty, eps=0.125)
    assert_equal(empty_shifted.ndim, 2)
    print("empty_shifted", empty_shifted.shape[0], empty_shifted.shape[1])

    var floats = zeros[DType.float32](Shape(8))
    floats[Item(1)] = 2.5
    floats[Item(3)] = -0.0
    floats[Item(7)] = 2.5
    var doubles = zeros[DType.float64](Shape(9))
    doubles[Item(2)] = 0.25
    doubles[Item(6)] = 0.25
    var strided = floats.view_with_layout(Shape(4), NDArrayStrides(-2), 7)
    var offset = doubles.view_with_layout(Shape(4), NDArrayStrides(2), 2)
    _scores("strided", strided, offset)

    var large_truth = zeros[DType.int64](Shape(100_000))
    var large_pred = zeros[DType.int64](Shape(100_000))
    for i in range(large_truth.size):
        large_truth[Item(i)] = Int64(i % 2)
        large_pred[Item(i)] = Int64((i // 3) % 2)
    _scores("large", large_truth, large_pred)

    # A score must visit only the observed cells even with many clusters.
    var dispersed = zeros[DType.int64](Shape(100_000))
    for i in range(dispersed.size):
        dispersed[Item(i)] = Int64(i)
    _scores("many_clusters", dispersed, dispersed)

    var invalid = zeros[DType.float64](Shape(1))
    var matrix = zeros[DType.int64](Shape(4, 1))
    invalid[Item(0)] = nan[DType.float64]()
    comptime for metric in range(5):
        _reject[metric](truth, single)
        _reject[metric](matrix, prediction)
        _reject[metric](truth, matrix)
        _reject[metric](invalid, single)
    invalid[Item(0)] = inf[DType.float64]()
    _reject[2](single, invalid)
    _reject[2](StringTarget(names, 4, 1), clusters)
    _reject_eps(truth, -0.125)
    _reject_eps(truth, nan[DType.float64]())
    print("error_checks", 24)
