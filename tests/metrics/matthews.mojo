"""Dense Matthews correlation contracts and values for the pinned oracle."""

from std.math import inf
from std.testing import assert_equal, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.metrics import matthews_corrcoef
from numojo import Shape, Strides, array


def check_scores() raises:
    var truth: List[Int] = [0, 0, 1, 1, 2, 2, 3]
    var predicted: List[Int] = [2, 2, 0, 0, 1, 1, 3]
    print("multiclass", matthews_corrcoef(truth, predicted))
    var backing = array[DType.float64]([0, 2.5, 1, 2, 2, 1, 4], [7])
    var weights = backing.view_with_layout(Shape(7), Strides(-1), 6)
    print("weighted", matthews_corrcoef(truth, predicted, sample_weight=weights.view()))

    var binary: List[Int] = [0, 0, 1, 1]
    var inverse: List[Int] = [1, 1, 0, 0]
    print("inverse", matthews_corrcoef(binary, inverse))
    print("constant_prediction", matthews_corrcoef(binary, [0, 0, 0, 0]))
    print("single_class", matthews_corrcoef([2, 2], [2, 2]))
    print("zero_weight_class", matthews_corrcoef(
        [0, 1, 2], [1, 0, 2], sample_weight=array[DType.float64]([1, 1, 0], [3]),
    ))
    print("signed_zero_total", matthews_corrcoef(
        [0, 1], [0, 1], sample_weight=array[DType.float64]([1, -1], [2]),
    ))
    print("signed_negative_variance", matthews_corrcoef(
        [0, 0, 1], [0, 1, 0], sample_weight=array[DType.float64]([2, -1, 1], [3]),
    ))

    var text: List[String] = ["a", "Ω", "é", "Ω"]
    var estimates: List[String] = ["é", "Ω", "", "Ω"]
    print("string_list", matthews_corrcoef(text, estimates))
    print("string_column", matthews_corrcoef(
        StringTarget(text, 4, 1), StringTarget(estimates),
    ))

    var numeric = array[DType.float32]([-0.0, 3, 0.0], [3, 1])
    var pred_backing = array[DType.float32]([3, 99, -0.0, 99, 0.0], [5])
    var numeric_predicted = pred_backing.view_with_layout(Shape(3), Strides(-2), 4)
    print("float32_strided_column", matthews_corrcoef(numeric, numeric_predicted))

    var extremes = array[DType.int64]([9223372036854775806, 9223372036854775807], [2])
    var flipped = extremes.view_with_layout(Shape(2), Strides(-1), 1)
    print("int64_labels", matthews_corrcoef(extremes, flipped))

    var long_truth = List[Int](capacity=70000)
    var long_predicted = List[Int](capacity=70000)
    for row in range(70000):
        long_truth.append(row % 2)
        long_predicted.append((row + Int(row % 7 == 0)) % 2)
    print("large_counts", matthews_corrcoef(long_truth, long_predicted))

    # A large class vocabulary with one observed cell in each row.
    var distinct = List[Int](capacity=16384)
    for label in range(16384):
        distinct.append(label)
    assert_equal(matthews_corrcoef(distinct, distinct), 1.0)


def check_errors() raises:
    var truth: List[Int] = [0, 1]
    var predicted: List[Int] = [1, 0]
    with assert_raises(contains="ValueError:"):
        _ = matthews_corrcoef(List[Int](), List[Int]())
    with assert_raises(contains="ValueError:"):
        _ = matthews_corrcoef(truth, [1])
    with assert_raises(contains="must be a vector"):
        _ = matthews_corrcoef(
            truth, predicted, sample_weight=array[DType.float64]([1, 1], [2, 1]),
        )
    with assert_raises(contains="one value per sample"):
        _ = matthews_corrcoef(
            truth, predicted, sample_weight=array[DType.float64]([1], [1]),
        )
    with assert_raises(contains="nonzero"):
        _ = matthews_corrcoef(
            truth, predicted, sample_weight=array[DType.float64]([0, 0], [2]),
        )
    with assert_raises(contains="finite"):
        _ = matthews_corrcoef(
            truth, predicted,
            sample_weight=array[DType.float64]([1, inf[DType.float64]()], [2]),
        )
    with assert_raises(contains="binary or multiclass"):
        var multilabel = array[DType.int64]([1, 0, 1, 1], [2, 2])
        _ = matthews_corrcoef(multilabel, multilabel)
    with assert_raises(contains="binary or multiclass"):
        var continuous = array[DType.float64]([0.5, 1.5], [2])
        _ = matthews_corrcoef(continuous, continuous)


def main() raises:
    check_scores()
    check_errors()
