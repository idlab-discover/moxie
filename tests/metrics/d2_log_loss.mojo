"""Dense D² log loss contract and pinned-oracle cases."""
from std.math import nan
from std.testing import assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.metrics import d2_log_loss_score
from numojo import NDArray, NDArrayStrides, Shape, array


def main() raises:
    var truth: List[Int] = [0, 1, 0]
    var classes: List[Int] = [0, 1]
    var binary = array[DType.float64]([0.1, 0.7, 0.2], [3])
    var column = array[DType.float64]([0.1, 0.7, 0.2], [3, 1])
    var weights = array[DType.float64]([0.5, 2.0, 1.0], [3])
    var zeros = array[DType.float64]([0.0, 0.0, 0.0], [3])
    var cancel = array[DType.float64]([1.0, -1.0, 0.0], [3])
    var signed = array[DType.float64]([-2.0, 1.0, 2.0], [3])
    var multiclass = array[DType.float64](
        [0.2, 0.7, 0.1, 0.6, 0.2, 0.2, 0.6, 0.1, 0.3], [3, 3],
    )
    var indicators = array[DType.int64]([1, 1, 0, 0, 0, 1], [3, 2])
    var string_truth: List[String] = ["z", "a", "z"]
    var binary32 = array[DType.float32]([0.0, 0.0, 0.0], [3])

    print("binary", d2_log_loss_score(truth, binary), d2_log_loss_score(truth, column))
    print("weighted", d2_log_loss_score(truth, binary, sample_weight=weights.view()))
    var baseline = array[DType.float64]([4.0 / 7.0, 4.0 / 7.0, 4.0 / 7.0], [3])
    print("baseline", d2_log_loss_score(truth, baseline, sample_weight=weights.view()))
    print("perfect", d2_log_loss_score(truth, array[DType.float64]([0.0, 1.0, 0.0], [3])))
    print("signed", d2_log_loss_score([0, 1, 1], binary, sample_weight=signed.view()))
    print("strings", d2_log_loss_score(string_truth, binary))
    print("string_target", d2_log_loss_score(StringTarget(["a", "z", "a"], 3, 1), column))
    print("float32", d2_log_loss_score(truth, binary32))
    print("one_class", d2_log_loss_score([0, 0, 0], zeros, labels=classes.copy()))
    print("one_class32", d2_log_loss_score([0, 0, 0], binary32, labels=classes.copy()))
    print("missing_class", d2_log_loss_score(truth, multiclass, labels=List[Int]([0, 2, 1])))
    var reverse = multiclass.view_with_layout(Shape(3, 3), NDArrayStrides(-3, -1), 8)
    var reverse_weights = weights.view_with_layout(Shape(3), NDArrayStrides(-1), 2)
    print("strided", d2_log_loss_score([2, 1, 0], reverse, sample_weight=reverse_weights^))
    print("indicator", d2_log_loss_score(indicators, column, sample_weight=weights.view()))
    print(
        "unnormalized",
        d2_log_loss_score(truth, array[DType.float64]([0.2, 0.6, 0.3, 0.6, 0.1, 0.1], [3, 2])),
    )
    print("single", d2_log_loss_score([0], array[DType.float64]([0.5], [1])))
    print("empty", d2_log_loss_score(List[Int](), NDArray[DType.float64](Shape(0))))

    with assert_raises(contains="ValueError"):
        _ = d2_log_loss_score([0, 0, 0], binary)
    with assert_raises(contains="ValueError"):
        _ = d2_log_loss_score(truth, multiclass)
    with assert_raises(contains="ValueError"):
        _ = d2_log_loss_score(truth, binary, labels=List[Int]([0, 2]))
    with assert_raises(contains="ValueError"):
        _ = d2_log_loss_score([0, 1], binary)
    with assert_raises(contains="ValueError"):
        _ = d2_log_loss_score(truth, array[DType.float64]([0.0, 0.5, nan[DType.float64]()], [3]))
    with assert_raises(contains="ValueError"):
        _ = d2_log_loss_score(truth, binary, sample_weight=column.view())
    with assert_raises(contains="ValueError"):
        _ = d2_log_loss_score(truth, binary, sample_weight=zeros.view())
    with assert_raises(contains="ZeroDivisionError"):
        _ = d2_log_loss_score(truth, binary, sample_weight=cancel.view())
    with assert_raises(contains="ZeroDivisionError"):
        _ = d2_log_loss_score(array[DType.int64]([0, 0, 0, 0, 0, 0], [3, 2]), binary)
