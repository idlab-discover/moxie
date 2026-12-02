"""Native contracts and oracle fixtures for clustering information metrics."""

from std.math import inf, nan
from std.testing import assert_equal, assert_true

from moxie.utils.multiclass import StringTarget
from moxie.metrics import (
    adjusted_mutual_info_score,
    completeness_score,
    homogeneity_completeness_v_measure,
    homogeneity_score,
    mutual_info_score,
    normalized_mutual_info_score,
    v_measure_score,
)
from moxie.metrics.cluster import contingency_matrix, entropy, expected_mutual_information
from moxie.metrics.cluster import normalized_mutual_info_score as cluster_nmi
from numojo import Item, NDArray, NDArrayStrides, Shape, zeros

comptime Counts = NDArray[DType.int64]


def _scores(name: String, truth: Some[Movable], prediction: Some[Movable]) raises:
    var score = homogeneity_completeness_v_measure(truth, prediction, beta=2.5)
    assert_equal(score[0], homogeneity_score(truth, prediction))
    assert_equal(score[1], completeness_score(truth, prediction))
    assert_equal(score[2], v_measure_score(truth, prediction, beta=2.5))
    print(
        name, entropy(truth), entropy(prediction),
        score[0], score[1], score[2], v_measure_score(truth, prediction),
    )
    if name != "empty":
        print(name + "_mi", mutual_info_score(truth, prediction))
    for mean in List[String](["min", "geometric", "arithmetic", "max"]):
        print(
            name + "_" + mean,
            normalized_mutual_info_score(truth, prediction, average_method=mean),
            adjusted_mutual_info_score(truth, prediction, average_method=mean),
        )


def _matrix_scores(name: String, matrix: Counts, count: Int) raises:
    print(name, mutual_info_score(contingency=matrix), expected_mutual_information(matrix, count))


def _reject[Operation: def () raises -> Float64](operation: Operation, expected: String) raises:
    try:
        _ = operation()
    except error:
        assert_true(String(error).startswith(expected))
        return
    raise Error("invalid clustering inputs accepted")


def main() raises:
    var a: List[Int] = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]
    var b: List[Int] = [1, 1, 1, 1, 2, 1, 2, 2, 2, 2, 3, 1, 3, 3, 3, 2, 2]
    var empty = List[Int]()
    var joined: List[Int] = [0, 0, 0, 0]
    var half: List[Int] = [0, 0, 1, 1]
    var independent: List[Int] = [0, 1, 0, 1]
    var distinct: List[Int] = [0, 1, 2, 3]
    var names = StringTarget(List[String](["é", "a", "a", "z", "z", "z", "z"]))
    var cluster: List[Int] = [50, 50, 50, 50, -4, -4, -4]
    _scores("reference", a, b)
    _scores("reverse", b, a)
    _scores("empty", empty, empty)
    _scores("joined", joined, joined)
    _scores("constant", joined, half)
    _scores("independent", half, independent)
    _scores("same", half, half)
    _scores("distinct", distinct, distinct)
    _scores("mixed", names, cluster)
    _scores("split", List[Int]([0, 0, 0, 1, 1, 1]), List[Int]([0, 0, 1, 2, 2, 3]))
    _scores("skewed", List[Int]([0, 0, 0, 0, 0, 0, 0, 1]), List[Int]([2, 2, 2, 2, 2, 2, 3, 2]))

    var n: Int = 1_870
    var repeated_a = Counts(Shape(n))
    var repeated_b = Counts(Shape(n))
    var backing = zeros[DType.float32](Shape(n * 2))
    for i in range(n):
        repeated_a[Item(i)] = Int64(a[i % len(a)])
        repeated_b[Item(i)] = Int64(b[i % len(b)])
        backing[Item(n * 2 - 1 - 2 * i)] = Float32(a[i % len(a)])
    _scores("repeated", repeated_a, repeated_b)
    var strided = backing.view_with_layout(Shape(n), NDArrayStrides(-2), n * 2 - 1)
    _scores("strided", strided, repeated_b)
    _matrix_scores("matrix", contingency_matrix(a, b), len(a))

    var matrix = zeros[DType.int64](Shape(2, 6))
    matrix[Item(0, 5)] = 12
    matrix[Item(0, 1)] = 1
    matrix[Item(1, 5)] = 2
    matrix[Item(1, 1)] = 3
    var layout = matrix.view_with_layout(Shape(2, 3), NDArrayStrides(6, -2), 5)
    _matrix_scores("strided_matrix", layout, 18)
    _matrix_scores("constant_matrix", contingency_matrix(joined, independent), 4)
    var large = zeros[DType.int64](Shape(1, 1))
    large[Item(0, 0)] = 70_000
    _matrix_scores("overflow_reference", large, 70_000)
    print("beta_zero", v_measure_score(a, b, beta=0.0))

    # The true marginal products exceed Int64, but the answer is still ln(2).
    var wide_counts = zeros[DType.int64](Shape(2, 2))
    wide_counts[Item(0, 0)] = 4_000_000_000
    wide_counts[Item(1, 1)] = 4_000_000_000
    assert_true(abs(mutual_info_score(contingency=wide_counts) - 0.6931471805599453) < 1e-15)

    # High cardinality requires no dense Cartesian-product allocation.
    var unique = Counts(Shape(100_000))
    var groups = Counts(Shape(unique.size))
    for i in range(unique.size):
        unique[Item(i)] = Int64(i)
        groups[Item(i)] = Int64(i % 2)
    print("many_clusters", mutual_info_score(unique, groups), cluster_nmi(unique, groups))
    print("dispersed", mutual_info_score(unique, unique), cluster_nmi(unique, unique))
    assert_equal(adjusted_mutual_info_score(unique, groups, average_method="min"), 1.0)
    assert_equal(adjusted_mutual_info_score(unique, groups), 0.0)
    assert_equal(adjusted_mutual_info_score(unique, unique), 1.0)

    var invalid = zeros[DType.float64](Shape(1))
    invalid[Item(0)] = nan[DType.float64]()
    var negative = zeros[DType.int64](Shape(1, 1))
    negative[Item(0, 0)] = -1
    var overflow = zeros[DType.int64](Shape(1, 2))
    overflow[Item(0, 0)] = Int64.MAX
    overflow[Item(0, 1)] = 1

    def empty_information() raises {imm empty} -> Float64:
        return mutual_info_score(empty, empty)

    def bad_lengths() raises {imm a, imm empty} -> Float64:
        return mutual_info_score(a, empty)

    def bad_labels() raises {imm invalid} -> Float64:
        return adjusted_mutual_info_score(invalid, List[Int]([0]))

    def bad_average() raises {imm a} -> Float64:
        return normalized_mutual_info_score(a, a, average_method="mean")

    def bad_beta() raises {imm a} -> Float64:
        return v_measure_score(a, a, beta=inf[DType.float64]())

    def undefined_beta() raises {imm joined, imm half} -> Float64:
        return v_measure_score(joined, half, beta=0.0)

    def bad_rank() raises {imm unique} -> Float64:
        return mutual_info_score(contingency=unique)

    def bad_count() raises {imm negative} -> Float64:
        return mutual_info_score(contingency=negative)

    def bad_total() raises {imm overflow} -> Float64:
        return expected_mutual_information(overflow, 0)

    def bad_sample_count() raises {imm layout} -> Float64:
        return expected_mutual_information(layout, 17)

    _reject(empty_information, "ValueError:")
    _reject(bad_lengths, "ValueError:")
    _reject(bad_labels, "ValueError:")
    _reject(bad_average, "ValueError:")
    _reject(bad_beta, "ValueError:")
    _reject(undefined_beta, "ZeroDivisionError:")
    _reject(bad_rank, "ValueError:")
    _reject(bad_count, "ValueError:")
    _reject(bad_total, "ValueError:")
    _reject(bad_sample_count, "ValueError:")
    print("error_checks", 10)
