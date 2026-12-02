"""Exercise the public dense hinge loss overloads."""

from std.math import inf, nan
from std.testing import assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.metrics import hinge_loss
from numojo import NDArrayStrides, Shape, array, zeros


def main() raises:
    var binary: List[Int] = [0, 2, 2, 0]
    var decisions = array[DType.float64]([-8.5, 0.5, 1.5, -0.3], [4])
    var weights = array[DType.float64]([1, 2, 0, 4], [4])
    print("binary", hinge_loss(binary, decisions))
    print("weighted", hinge_loss(binary, decisions, sample_weight=weights.view()))
    var strings: List[String] = ["no", "yes", "yes", "no"]
    var column = array[DType.float32]([-8.5, 0.5, 1.5, -0.3], [4, 1])
    print("string_column", hinge_loss(StringTarget(strings, 4, 1), column))
    var extreme = array[DType.int64](
        [9223372036854775806, 9223372036854775807, 9223372036854775807, 9223372036854775806],
        [4, 1],
    )
    print("int64_labels", hinge_loss(extreme, decisions))
    var binary_labels: List[Int] = [0, 2]
    print("singleton", hinge_loss([2, 2, 2, 2], decisions, labels=binary_labels^))
    print("integer_decisions", hinge_loss(binary, array[DType.int64]([-3, 1, 0, 1], [4])))
    var large_decisions = array[DType.int64](
        [9007199254740992, 9007199254740993, 0, 1, 1, 1, 0, 0, 1], [3, 3],
    )
    print("integer_margin", hinge_loss([0, 1, 2], large_decisions))

    var scores = array[DType.float32]([1, 0, -1, 2, 3, 4, 1, 1, 1, 3, 0, -1], [4, 3])
    var numeric = array[DType.float64]([-0.0, 4, 2, 0], [4, 1])
    print("multiclass_f32", hinge_loss(numeric, scores))
    var multiclass_labels: List[Float64] = [4, 0, 2, 4]
    print(
        "explicit_labels",
        hinge_loss(
            array[DType.float64]([-0.0, 4, 4, 0], [4]), scores,
            labels=multiclass_labels^, sample_weight=weights.view(),
        ),
    )
    var names: List[String] = ["é", "a", "β", "a"]
    var backing = array[DType.float64]([1, 2, 1, 3, 0, 3, 1, 0, -1, 4, 1, -1], [3, 4])
    var strided = backing.view_with_layout(Shape(4, 3), NDArrayStrides(-1, 4), 3)
    var reversed_weights = weights.view_with_layout(Shape(4), NDArrayStrides(-1), 3)
    print("strided", hinge_loss(names, strided, sample_weight=reversed_weights^))
    var signed = array[DType.float64]([1, -2, 0, 4], [4])
    print("signed", hinge_loss(binary, decisions, sample_weight=signed^))

    with assert_raises(contains="inconsistent numbers of samples"):
        _ = hinge_loss([0], decisions)
    var empty = List[Int]()
    with assert_raises(contains="at least one sample"):
        _ = hinge_loss(empty, zeros[DType.float64](Shape(0)))
    with assert_raises(contains="vector or matrix"):
        _ = hinge_loss(binary, zeros[DType.float64](Shape(4, 1, 1)))
    with assert_raises(contains="one column per class"):
        _ = hinge_loss(numeric, decisions)
    with assert_raises(contains="binary decisions require one column"):
        _ = hinge_loss(binary, scores)
    var incomplete: List[Int] = [0, 1, 3]
    with assert_raises(contains="labels absent"):
        _ = hinge_loss(binary, scores, labels=incomplete^)
    with assert_raises(contains="pred_decision must be finite"):
        _ = hinge_loss(binary, array[DType.float64]([0.0, inf[DType.float64](), 0.0, 0.0], [4]))
    with assert_raises(contains="pred_decision must be finite"):
        _ = hinge_loss(numeric, array[DType.float32](
            [nan[DType.float32](), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [4, 3],
        ))
    with assert_raises(contains="sample_weight must be a vector"):
        _ = hinge_loss(binary, decisions, sample_weight=zeros[DType.float64](Shape(4, 1)))
    with assert_raises(contains="sample weights sum to zero"):
        _ = hinge_loss(
            binary, decisions, sample_weight=array[DType.float64]([1, -1, 0, 0], [4]),
        )
    with assert_raises(contains="sample_weight must contain a nonzero value"):
        _ = hinge_loss(binary, decisions, sample_weight=zeros[DType.float64](Shape(4)))
    var too_few_labels: List[Float64] = [0, 2]
    with assert_raises(contains="at most two observed classes"):
        _ = hinge_loss(numeric, decisions, labels=too_few_labels^)
    with assert_raises(contains="expected binary or multiclass targets"):
        _ = hinge_loss(array[DType.float64]([0.5, 1, 2, 1], [4]), decisions)
