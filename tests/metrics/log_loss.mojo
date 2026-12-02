"""Dense probability loss contract and pinned-oracle cases."""
from std.math import inf, nan
from std.testing import assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.metrics import log_loss
from numojo import NDArray, NDArrayStrides, Shape


def array[dtype: DType = DType.float64](
    values: List[Scalar[dtype]], shape: Shape
) raises -> NDArray[dtype]:
    var result = NDArray[dtype](shape)
    for i in range(len(values)):
        result.unsafe_set(i, values[i])
    return result^


def main() raises:
    var binary = array([0.1, 0.7, 0.2], Shape(3))
    var column = array([0.1, 0.7, 0.2], Shape(3, 1))
    var truth: List[Int] = [0, 1, 0]
    var binary_classes: List[Int] = [0, 1]
    var multiclass_classes: List[Int] = [0, 1, 2]
    var string_truth: List[String] = ["z", "a", "z"]
    var string_classes: List[String] = ["z", "a", "é"]
    var float_classes: List[Float32] = [0, 1]
    var indicator_classes: List[Int64] = [0, 1]
    var wrong_classes: List[Int] = [0, 2]
    var duplicate_classes: List[Int] = [0, 1, 1]
    print("binary", log_loss(truth, binary), log_loss(truth, column))
    var multiclass = array([0.2, 0.7, 0.1, 0.6, 0.2, 0.2, 0.6, 0.1, 0.3], Shape(3, 3))
    var weights = array([0.5, 2.0, 1.0], Shape(3))
    print(
        "multiclass",
        log_loss([1, 0, 2], multiclass, sample_weight=weights.view()),
        log_loss([1, 0, 2], multiclass, sample_weight=weights.view(), normalize=False),
    )
    print("missing_class", log_loss([1, 0, 1], multiclass, labels=multiclass_classes^))
    print("strings", log_loss(string_truth, multiclass, labels=string_classes^))
    print("string_target", log_loss(StringTarget(["a", "z", "a"], 3, 1), column))
    var extreme = array[DType.int64](
        [9223372036854775807, 9223372036854775806, 9223372036854775807], Shape(3, 1)
    )
    print("int64_identity", log_loss(extreme, binary))
    var float_labels = array[DType.float32]([-0.0, 1.0, 0.0], Shape(3))
    print("signed_zero", log_loss(float_labels, binary, labels=float_classes^))

    var reverse = multiclass.view_with_layout(Shape(3, 3), NDArrayStrides(-3, -1), 8)
    var reverse_weights = weights.view_with_layout(Shape(3), NDArrayStrides(-1), 2)
    print("strided", log_loss([2, 1, 0], reverse, sample_weight=reverse_weights^))
    var labels = array[DType.int64]([1, 1, 0, 0, 0, 1], Shape(3, 2))
    var indicator_prob = array([0.3, 0.7, 0.4, 0.6, 0.2, 0.8], Shape(3, 2))
    print(
        "indicator",
        log_loss(labels, indicator_prob),
        log_loss(labels, column, sample_weight=weights.view()),
    )
    var nonunit = array([0.2, 0.6, 0.3, 0.6, 0.1, 0.1], Shape(3, 2))
    print("unnormalized", log_loss(truth, nonunit))
    var endpoints = array([0.0, 0.0, 0.0], Shape(3))
    var endpoints32 = array[DType.float32]([0.0, 0.0, 0.0], Shape(3))
    print(
        "endpoints64", log_loss(truth, endpoints),
        log_loss([0, 0, 0], endpoints, labels=binary_classes.copy()),
    )
    print(
        "endpoints32", log_loss(truth, endpoints32),
        log_loss([0, 0, 0], endpoints32, labels=binary_classes.copy()),
    )
    var cancel = array([1.0, -1.0, 0.0], Shape(3))
    print("signed_total", log_loss(truth, binary, normalize=False, sample_weight=cancel.view()))

    with assert_raises(contains="ValueError"):
        _ = log_loss([0, 0, 0], binary)
    with assert_raises(contains="ValueError"):
        _ = log_loss(truth, multiclass)
    with assert_raises(contains="ValueError"):
        _ = log_loss(truth, binary, labels=wrong_classes^)
    with assert_raises(contains="ValueError"):
        _ = log_loss(truth, binary, labels=duplicate_classes^)
    with assert_raises(contains="ValueError"):
        _ = log_loss([0, 1], binary)
    with assert_raises(contains="ValueError"):
        _ = log_loss(truth, array([0.0, 0.5, 1.01], Shape(3)))
    with assert_raises(contains="ValueError"):
        _ = log_loss(truth, array([0.0, 0.5, -0.01], Shape(3)))
    with assert_raises(contains="ValueError"):
        _ = log_loss(truth, array([0.0, 0.5, nan[DType.float64]()], Shape(3)))
    with assert_raises(contains="ValueError"):
        _ = log_loss(truth, array([0.0, 0.5, inf[DType.float64]()], Shape(3)))
    with assert_raises(contains="ValueError"):
        _ = log_loss(truth, array([0.0, 0.5, 1.0], Shape(3, 1, 1)))
    with assert_raises(contains="ValueError"):
        _ = log_loss(truth, NDArray[DType.float64](Shape(3, 0)))
    with assert_raises(contains="ValueError"):
        _ = log_loss(List[Int](), NDArray[DType.float64](Shape(0)), labels=binary_classes.copy())
    with assert_raises(contains="ValueError"):
        _ = log_loss(truth, binary, sample_weight=column.view())
    with assert_raises(contains="ValueError"):
        _ = log_loss(truth, binary, normalize=False, sample_weight=endpoints.view())
    with assert_raises(contains="ZeroDivisionError"):
        _ = log_loss(truth, binary, sample_weight=cancel.view())
    with assert_raises(contains="ValueError"):
        _ = log_loss(labels, indicator_prob, labels=indicator_classes^)
    with assert_raises(contains="ValueError"):
        _ = log_loss(array([0.1, 1.0, 0.0], Shape(3)), binary)
