"""Dense Brier loss and skill score contract cases."""
from std.math import inf, nan
from std.testing import assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.metrics import brier_score_loss, d2_brier_score
from numojo import NDArray, NDArrayStrides, Shape, array


def main() raises:
    var truth: List[Int] = [0, 1, 0]
    var binary = array[DType.float64]([0.1, 0.7, 0.2], [3])
    var column = binary.view_with_layout(Shape(3, 1), NDArrayStrides(1, 1), 0)
    var weights = array[DType.float64]([0.5, 2, 1], [3])
    var matrix = array[DType.float64](
        [0.2, 0.7, 0.1, 0.6, 0.2, 0.2, 0.6, 0.1, 0.3], [3, 3],
    )
    var multiclass: List[Int] = [1, 0, 2]
    var indicator = array[DType.int64]([1, 0, 1, 0, 1, 0, 1, 0, 0], [3, 3])
    print(
        "binary", brier_score_loss(truth, binary), brier_score_loss(truth, column, scale_by_half=False),
        d2_brier_score(truth, column),
    )
    print(
        "nonstandard", brier_score_loss([-2, 0, -2], binary),
        d2_brier_score([7, 8, 7], binary, pos_label=7, labels=List[Int]([1])),
    )
    print(
        "multiclass", brier_score_loss(multiclass, matrix, sample_weight=weights.view()),
        brier_score_loss(multiclass, matrix, scale_by_half=True),
        d2_brier_score(multiclass, matrix, sample_weight=weights.view()),
    )
    var target = array[DType.float64]([-0.0, 1.0, 0.0], [3, 1])
    var order: List[Float64] = [-0.0, 2.0, 1.0]
    print("explicit", brier_score_loss(target, matrix, labels=order^, pos_label=2.0))
    var strings = StringTarget(["ant", "zebra", "ant"], 3, 1)
    print(
        "strings", brier_score_loss(strings, binary, pos_label=String("ant")),
        d2_brier_score(strings, binary, pos_label=String("zebra")),
        d2_brier_score(["elm", "ant", "zebra"], matrix),
    )
    var reverse = matrix.view_with_layout(Shape(3, 3), NDArrayStrides(-3, -1), 8)
    var reverse_weights = weights.view_with_layout(Shape(3), NDArrayStrides(-1), 2)
    print(
        "strided", brier_score_loss([2, 0, 1], reverse, sample_weight=reverse_weights.view()),
        d2_brier_score([2, 0, 1], reverse, sample_weight=reverse_weights.view()),
    )
    print("indicator", brier_score_loss(indicator, matrix), d2_brier_score(indicator, matrix))
    var binary32 = array[DType.float32]([0.1, 0.7, 0.2], [3])
    print("float32", brier_score_loss(truth, binary32), d2_brier_score(truth, binary32))
    var signed = array[DType.float64]([-0.5, 2, 1], [3])
    var baseline = array[DType.float64]([4.0 / 7.0, 4.0 / 7.0, 4.0 / 7.0], [3])
    print(
        "signed", brier_score_loss(truth, binary, sample_weight=signed.view()),
        d2_brier_score(truth, binary, sample_weight=signed^),
    )
    print("baseline", d2_brier_score(truth, baseline, sample_weight=weights.view()))
    var unnormalized = array[DType.float64]([0.2, 0.6, 0.3, 0.6, 0.1, 0.1], [3, 2])
    print("unnormalized", brier_score_loss(truth, unnormalized), d2_brier_score(truth, unnormalized))
    var zeros = array[DType.float64]([0, 0, 0], [3])
    print(
        "constant", d2_brier_score([0, 0, 0], binary),
        d2_brier_score([0, 0, 0], zeros),
    )
    print(
        "undefined", d2_brier_score([1], array[DType.float64]([0.5], [1])),
        d2_brier_score(List[Int](), NDArray[DType.float64](Shape(0))),
    )

    with assert_raises(contains="ValueError"):
        _ = brier_score_loss(["ant", "zebra", "ant"], binary)
    with assert_raises(contains="ValueError"):
        _ = d2_brier_score(multiclass, column)
    with assert_raises(contains="ValueError"):
        _ = brier_score_loss(truth, matrix)
    with assert_raises(contains="ValueError"):
        _ = d2_brier_score([0, 0, 0], unnormalized)
    with assert_raises(contains="ValueError"):
        _ = brier_score_loss(truth, matrix, labels=List[Int]([0, 2, 2]))
    with assert_raises(contains="ValueError"):
        _ = brier_score_loss(truth, matrix, labels=List[Int]([0, 2, 3]))
    with assert_raises(contains="ValueError"):
        var indicator_labels: List[Int64] = [0, 1, 2]
        _ = d2_brier_score(indicator, matrix, labels=indicator_labels^)
    with assert_raises(contains="ValueError"):
        _ = brier_score_loss(array[DType.float64]([0.1, 1, 0], [3]), binary)
    with assert_raises(contains="ValueError"):
        _ = brier_score_loss(truth, array[DType.float64]([0, 0.5, 1.01], [3]))
    with assert_raises(contains="ValueError"):
        _ = brier_score_loss(truth, array[DType.float64]([0, 0.5, -0.01], [3]))
    with assert_raises(contains="ValueError"):
        _ = d2_brier_score(truth, array[DType.float64]([0, 0.5, nan[DType.float64]()], [3]))
    with assert_raises(contains="ValueError"):
        _ = d2_brier_score(truth, array[DType.float64]([0, 0.5, inf[DType.float64]()], [3]))
    with assert_raises(contains="ValueError"):
        _ = d2_brier_score([0, 1], binary)
    with assert_raises(contains="ValueError"):
        _ = brier_score_loss(truth, binary, sample_weight=column.view())
    with assert_raises(contains="ValueError"):
        _ = brier_score_loss(truth, binary, sample_weight=zeros.view())
    with assert_raises(contains="ZeroDivisionError"):
        _ = d2_brier_score(truth, binary, sample_weight=array[DType.float64]([1, -1, 0], [3]))
