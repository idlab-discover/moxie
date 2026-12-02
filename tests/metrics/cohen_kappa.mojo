"""Exercise dense Cohen's kappa through the public metrics API."""
from std.math import inf, nan
from std.testing import assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.metrics import cohen_kappa_score
from numojo import Shape, Strides, array, zeros


def main() raises:
    var y1: List[Int] = [0, 1, 2, 0, 1, 2]
    var y2: List[Int] = [0, 0, 1, 2, 1, 2]
    var weight = array[DType.float64]([4, 0, 1.5, 2, -1, 3], [6])
    var reverse_weight = weight.view_with_layout(Shape(6), Strides(-1), 5)
    print("nominal", cohen_kappa_score(y1, y2))
    print("symmetric", cohen_kappa_score(y2, y1))
    print("linear", cohen_kappa_score(y1, y2, weights="linear"))
    print("quadratic", cohen_kappa_score(y1, y2, weights="quadratic"))
    print("perfect", cohen_kappa_score(y1, y1))
    print("signed", cohen_kappa_score(y1, y2, sample_weight=weight.view()))
    print("strided_weight", cohen_kappa_score(
        y1, y2, weights="quadratic", sample_weight=reverse_weight^,
    ))
    var order: List[Int] = [2, 7, 0, 1]
    print("reordered", cohen_kappa_score(y1, y2, weights="linear", labels=order^))
    order = [2, 0]
    print("subset", cohen_kappa_score(y1, y2, weights="quadratic", labels=order^))
    order = [0, 1, 1, 2]
    print("duplicate", cohen_kappa_score(y1, y2, weights="linear", labels=order^))

    var string1: List[String] = ["é", "a", "β", "é", "a", "β"]
    var string2: List[String] = ["é", "é", "a", "β", "a", "β"]
    print("string_list", cohen_kappa_score(string1, string2, weights="linear"))
    print("string_target", cohen_kappa_score(
        StringTarget(string1^, 6, 1), StringTarget(string2^), sample_weight=weight.view(),
    ))

    var float1 = array[DType.float32]([0, 1, 2, -0.0, 1, 2], [6, 1])
    var float2 = array[DType.float32]([2, 1, 2, 1, -0.0, 0], [6])
    var reversed = float2.view_with_layout(Shape(6), Strides(-1), 5)
    var float_order: List[Float32] = [-0.0, 2, 1]
    print("float_column", cohen_kappa_score(
        float1, reversed, weights="quadratic", labels=float_order^,
    ))
    var large = array[DType.int64]([9223372036854775806, 9223372036854775807], [2])
    var reversed_large = large.view_with_layout(Shape(2), Strides(-1), 1)
    print("int64", cohen_kappa_score(large, reversed_large))

    var first: List[Int] = [1, 1, 2, 2]
    var second: List[Int] = [3, 3, 3, 3]
    order = [1, 2]
    print("empty_selection", cohen_kappa_score(
        first, second, labels=order.copy(), replace_undefined_by=-1,
    ))
    second = [1, 1, 3, 3]
    print("one_selected_class", cohen_kappa_score(
        first, second, labels=order^, weights="linear", replace_undefined_by=1,
    ))
    var singleton: List[Int] = [3, 3]
    print("singleton", cohen_kappa_score(singleton, singleton))
    var cancelling = array[DType.float64]([1, -1], [2])
    print("cancelled_weight", cohen_kappa_score(
        large, reversed_large, sample_weight=cancelling^,
    ))

    var empty = List[Int]()
    with assert_raises(contains="at least one sample"):
        _ = cohen_kappa_score(empty, empty)
    with assert_raises(contains="inconsistent"):
        _ = cohen_kappa_score(y1, first)
    with assert_raises(contains="labels must contain"):
        _ = cohen_kappa_score(y1, y2, labels=empty^)
    var missing: List[Int] = [3]
    with assert_raises(contains="specified label"):
        _ = cohen_kappa_score(y1, y2, labels=missing^)
    with assert_raises(contains="weights must be"):
        _ = cohen_kappa_score(y1, y2, weights="cubic")
    with assert_raises(contains="replace_undefined_by"):
        _ = cohen_kappa_score(y1, y2, replace_undefined_by=inf[DType.float64]())
    with assert_raises(contains="nonzero"):
        _ = cohen_kappa_score(y1, y2, sample_weight=zeros[DType.float64](Shape(6)))
    with assert_raises(contains="must be a vector"):
        _ = cohen_kappa_score(y1, y2, sample_weight=zeros[DType.float64](Shape(6, 1)))
    with assert_raises(contains="must be a vector"):
        _ = cohen_kappa_score(
            y1, y2, sample_weight=weight.view_with_layout(Shape(2), Strides(1), 0),
        )
    var invalid_weight = array[DType.float64]([nan[DType.float64](), 1], [2])
    with assert_raises(contains="must be finite"):
        _ = cohen_kappa_score(large, reversed_large, sample_weight=invalid_weight^)
    var indicator = array[DType.int64]([0, 1, 1, 0], [2, 2])
    with assert_raises(contains="expected binary or multiclass"):
        _ = cohen_kappa_score(indicator, indicator)
    var continuous = array[DType.float64]([0.5, 1.5], [2])
    with assert_raises(contains="expected binary or multiclass"):
        _ = cohen_kappa_score(continuous, continuous)
