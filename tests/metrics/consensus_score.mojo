"""Dense bicluster consensus inputs and assignment fixtures."""

from std.math import inf, nan
from std.testing import assert_equal, assert_raises

from moxie.cluster import SpectralCoclustering
from moxie.metrics import consensus_score
from moxie.metrics.cluster import consensus_score as cluster_consensus_score
from numojo import Item, NDArray, NDArrayStrides, Shape, ones, zeros


def _matrix[dtype: DType](values: List[List[Int]]) raises -> NDArray[dtype]:
    var result = zeros[dtype](Shape(len(values), len(values[0])))
    for row in range(result.shape[0]):
        for column in range(result.shape[1]):
            result[Item(row, column)] = Scalar[dtype](values[row][column])
    return result^


def _score_matrix(scores: NDArray[DType.float64]) raises -> Float64:
    var a_count = scores.shape[0]
    var b_count = scores.shape[1]
    var a = (ones[DType.bool](Shape(a_count, 2)), ones[DType.bool](Shape(a_count, 1)))
    var b = (ones[DType.bool](Shape(b_count, 1)), ones[DType.bool](Shape(b_count, 1)))

    def lookup(
        a_rows: NDArray[DType.bool], a_columns: NDArray[DType.bool],
        b_rows: NDArray[DType.bool], b_columns: NDArray[DType.bool],
        i: Int, j: Int,
    ) raises {imm scores} -> Float64:
        return scores[Item(i, j)]

    return consensus_score(a, b, similarity=lookup)


def main() raises:
    var rows = _matrix[DType.bool]([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]])
    var columns = _matrix[DType.bool]([[1, 0, 0], [0, 1, 0], [0, 1, 1]])
    var a = (rows.copy(), columns.copy())
    var subset = (
        rows.view_with_layout(Shape(2, 4), NDArrayStrides(-4, 1), offset=8),
        columns.view_with_layout(Shape(2, 3), NDArrayStrides(-3, 1), offset=6),
    )
    var mixed = (
        _matrix[DType.int32]([[1, 0, 0, 0], [0, 1, 1, 1]]),
        _matrix[DType.float32]([[0, 1, 0], [0, 1, 1]]),
    )
    var reversed = (
        rows.view_with_layout(Shape(3, 4), NDArrayStrides(4, -1), offset=3),
        columns.view_with_layout(Shape(3, 3), NDArrayStrides(3, -1), offset=2),
    )
    print("self", consensus_score(a, a))
    print("subset", consensus_score(a, subset))
    print("subset_reversed", cluster_consensus_score(subset, a, similarity="jaccard"))
    print("strides", consensus_score(reversed, mixed))
    print("mixed", consensus_score(a, mixed))
    print("mixed_reverse", consensus_score(mixed, a))

    # The largest individual edge prevents the optimal pair of matches.
    print("greedy_trap", _score_matrix(_matrix[DType.float64]([[9, 8], [8, 0]])))
    for a_count in range(1, 9):
        for b_count in range(1, 10):
            var scores = zeros[DType.float64](Shape(a_count, b_count))
            for i in range(a_count):
                for j in range(b_count):
                    var code = 67 * (i + 1) + 151 * (j + 1) + 131 * a_count + 37 * b_count
                    scores[Item(i, j)] = Float64((code * code * code) % 1009 - 500) / 127.0
            print("assignment_" + String(a_count) + "_" + String(b_count), _score_matrix(scores))

    var extreme = zeros[DType.float64](Shape(2, 2))
    for row in range(2):
        extreme[Item(row, 0)] = 1e308
        extreme[Item(row, 1)] = -1e308
    print("extreme_cost_range", _score_matrix(extreme))

    var constrained = _matrix[DType.float64]([[1, 2], [3, 4]])
    constrained[Item(0, 1)] = -inf[DType.float64]()
    constrained[Item(1, 0)] = -inf[DType.float64]()
    print("forbidden_edges", _score_matrix(constrained))
    constrained[Item(1, 1)] = -inf[DType.float64]()
    with assert_raises(contains="ValueError: bicluster assignment is infeasible"):
        _ = _score_matrix(constrained)
    constrained[Item(1, 1)] = inf[DType.float64]()
    with assert_raises(contains="ValueError: bicluster similarity contains invalid values"):
        _ = _score_matrix(constrained)
    constrained[Item(1, 1)] = nan[DType.float64]()
    with assert_raises(contains="ValueError: bicluster similarity contains invalid values"):
        _ = _score_matrix(constrained)

    with assert_raises(contains="ValueError: unknown bicluster similarity"):
        _ = consensus_score(a, a, similarity="unknown")
    with assert_raises(contains="ValueError: row and column memberships"):
        _ = consensus_score(a, (subset[0].copy(), columns.copy()))
    with assert_raises(contains="ValueError: Jaccard biclusters must describe the same grid"):
        _ = consensus_score(a, (columns.copy(), columns.copy()))
    with assert_raises(contains="ValueError: memberships must be nonempty"):
        _ = consensus_score(a, (zeros[DType.bool](Shape(0, 4)), zeros[DType.bool](Shape(0, 3))))
    with assert_raises(contains="ValueError: memberships must be nonempty"):
        _ = consensus_score(a, (zeros[DType.bool](Shape(3)), columns.copy()))
    var not_finite = mixed[1].copy()
    not_finite[Item(1, 1)] = nan[DType.float32]()
    with assert_raises(contains="ValueError: memberships must contain only finite values"):
        _ = consensus_score(a, (mixed[0].copy(), not_finite^))
    var empty_bicluster = (zeros[DType.bool](Shape(1, 4)), zeros[DType.bool](Shape(1, 3)))
    with assert_raises(contains="ValueError: bicluster similarity contains invalid values"):
        _ = consensus_score(empty_bicluster, empty_bicluster)
    assert_equal(consensus_score(a, empty_bicluster), 0.0)
    print("empty_overlap", consensus_score(a, empty_bicluster))
    print("error_checks", 10)

    var data = _matrix[DType.float64]([
        [8, 9, 1, 1], [10, 8, 1, 2], [1, 1, 9, 10], [2, 1, 8, 9],
    ])
    var truth = (
        _matrix[DType.bool]([[1, 1, 0, 0], [0, 0, 1, 1]]),
        _matrix[DType.bool]([[1, 1, 0, 0], [0, 0, 1, 1]]),
    )
    var model = SpectralCoclustering[DType.float64](n_clusters=2, random_state=0)
    _ = model.fit(data)
    print("fitted", consensus_score(model.biclusters_(), truth))
