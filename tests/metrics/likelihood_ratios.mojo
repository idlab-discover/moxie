"""Dense class likelihood ratio inputs for the pinned scikit-learn oracle."""
from std.math import inf
from std.testing import assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.metrics import class_likelihood_ratios
from numojo import Shape, Strides, array


def emit(name: String, ratios: Tuple[Float64, Float64]):
    var positive, negative = ratios
    print(name, positive, negative)


def main() raises:
    var truth: List[Int] = [0, 1, 0, 1, 0]
    var predicted: List[Int] = [1, 1, 0, 0, 0]
    emit("binary", class_likelihood_ratios(truth, predicted))
    var backing = array[DType.float64]([0.5, 2, 1.5, 2.5, 1], [5])
    var weights = backing.view_with_layout(Shape(5), Strides(-1), 4)
    emit("weighted", class_likelihood_ratios(truth, predicted, sample_weight=weights.view()))
    emit("signed", class_likelihood_ratios(
        truth, predicted, sample_weight=array[DType.float64]([1, 2, -0.5, 3, 2], [5]),
    ))

    var text: List[String] = ["dog", "cat", "dog", "cat", "dog"]
    var estimates: List[String] = ["cat", "cat", "dog", "dog", "dog"]
    emit("string_list", class_likelihood_ratios(text, estimates))
    emit("string_column", class_likelihood_ratios(
        StringTarget(text, 5, 1), StringTarget(estimates), labels=List[String](["dog", "cat"]),
    ))
    var numeric = array[DType.float32]([-0.0, 3, 0, 3, -0.0], [5, 1])
    var pred_backing = array[DType.float32]([0, 0, 0, 3, 3], [5])
    emit("float32_strided", class_likelihood_ratios(
        numeric, pred_backing.view_with_layout(Shape(5), Strides(-1), 4),
    ))

    emit("perfect", class_likelihood_ratios(truth, truth))
    emit("constant_negative", class_likelihood_ratios(
        truth, [0, 0, 0, 0, 0], replace_undefined_by=(Float64(1), Float64(1)),
    ))
    emit("constant_positive", class_likelihood_ratios(
        truth, [1, 1, 1, 1, 1], replace_undefined_by=(inf[DType.float64](), Float64(0.25)),
    ))
    emit("absent_positive", class_likelihood_ratios(
        [0, 0, 0, 0, 0], predicted,
    ))
    emit("explicit_absent_class", class_likelihood_ratios(
        [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], labels=List[Int]([0, 1]),
        replace_undefined_by=(Float64(2), Float64(0.25)),
    ))
    with assert_raises(contains="requires binary targets"):
        _ = class_likelihood_ratios(truth, [2, 1, 0, 0, 0], labels=List[Int]([0, 1]))
    with assert_raises(contains="requires two observed or specified labels"):
        _ = class_likelihood_ratios(truth, predicted, labels=List[Int]([1]))
    with assert_raises(contains="at least one specified label"):
        _ = class_likelihood_ratios(truth, predicted, labels=List[Int]([2, 3]))
    with assert_raises(contains="must be in [0, 1]"):
        _ = class_likelihood_ratios(truth, predicted, replace_undefined_by=(Float64(1), Float64(2)))
    with assert_raises(contains="sample_weight must be a vector"):
        _ = class_likelihood_ratios(
            truth, predicted, sample_weight=array[DType.float64]([1, 2], [2]),
        )
    with assert_raises(contains="sample_weight must contain a nonzero value"):
        _ = class_likelihood_ratios(
            truth, predicted, sample_weight=array[DType.float64]([0, 0, 0, 0, 0], [5]),
        )
    with assert_raises(contains="expected binary or multiclass"):
        var indicator = array[DType.int64]([0, 1, 1, 1], [2, 2])
        _ = class_likelihood_ratios(indicator, indicator)
