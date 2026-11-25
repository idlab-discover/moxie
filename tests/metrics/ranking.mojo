"""Dense binary ranking curves, scores and input validation."""

from std.math import inf, nan
from std.testing import assert_equal, assert_raises

from moxie._labels import StringTarget
from moxie.metrics import PrecisionRecallCurve, RocCurve
from moxie.metrics import auc, average_precision_score, precision_recall_curve
from moxie.metrics import roc_auc_score, roc_curve
from numojo import Item, NDArray, NDArrayStrides, Shape


def array[dtype: DType = DType.float64](
    values: List[Scalar[dtype]], shape: Shape
) raises -> NDArray[dtype]:
    var result = NDArray[dtype](shape)
    for i in range(len(values)):
        result.unsafe_set(i, values[i])
    return result^


def emit(name: String, values: NDArray[DType.float64]) raises:
    assert_equal(values.ndim, 1)
    print(name, end="")
    for i in range(values.shape[0]):
        print(" ", values[Item(i)], sep="", end="")
    print()


def emit_roc(name: String, curve: RocCurve) raises:
    emit(name + "_fpr", curve.fpr)
    emit(name + "_tpr", curve.tpr)
    emit(name + "_thresholds", curve.thresholds)


def emit_pr(name: String, curve: PrecisionRecallCurve) raises:
    emit(name + "_precision", curve.precision)
    emit(name + "_recall", curve.recall)
    emit(name + "_thresholds", curve.thresholds)


def main() raises:
    var toy = array([0.1, 0.4, 0.35, 0.8], Shape(4))
    var truth: List[Int] = [0, 0, 1, 1]
    var roc = roc_curve(truth, toy)
    emit_roc("toy_roc", roc)
    emit_pr("toy_pr", precision_recall_curve(truth, toy))
    print(
        "toy_scalar", auc(roc.fpr, roc.tpr), roc_auc_score(truth, toy),
        roc_auc_score(truth, toy, max_fpr=0.25), roc_auc_score(truth, toy, max_fpr=0.5),
        average_precision_score(truth, toy),
    )
    var ties = array([0.8, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2], Shape(7, 1))
    var binary = array[DType.float32]([1, 0, -0.0, 0, 0, 1, 1], Shape(7))
    var weights = array([1.5, 0.5, 1, 1, 1, 2, 0], Shape(7))
    emit_roc("weighted_roc", roc_curve(binary, ties, sample_weight=weights.view()))
    emit_roc(
        "weighted_roc_full",
        roc_curve(binary, ties, sample_weight=weights.view(), drop_intermediate=False),
    )
    emit_pr(
        "weighted_pr", precision_recall_curve(
            binary, ties, sample_weight=weights.view(), drop_intermediate=True,
        ),
    )
    emit_pr("weighted_pr_full", precision_recall_curve(binary, ties, sample_weight=weights.view()))
    print(
        "weighted_scalar", roc_auc_score(binary, ties, sample_weight=weights.view()),
        average_precision_score(binary, ties, sample_weight=weights.view()),
    )
    var strings: List[String] = ["no", "no", "yes", "yes"]
    var string_target = StringTarget(strings.copy(), 4, 1)
    emit_roc("strings_roc", roc_curve(string_target, toy, pos_label="no"))
    emit_pr("strings_pr", precision_recall_curve(string_target, toy, pos_label="yes"))
    print(
        "strings_scalar", roc_auc_score(string_target, toy),
        average_precision_score(string_target, toy, pos_label="yes"),
    )
    var float_scores = array[DType.float32]([0.2, 0.2, 0.1, 0.7], Shape(4))
    var reverse_scores = float_scores.view_with_layout(Shape(4), NDArrayStrides(-1), 3)
    var reverse_labels = array[DType.int64](
        [9223372036854775806, 9223372036854775807, 9223372036854775806, 9223372036854775807],
        Shape(4, 1),
    )
    emit_pr(
        "strided_pr", precision_recall_curve(
            reverse_labels, reverse_scores, pos_label=Int64(9223372036854775807),
        ),
    )
    print("strided_auc", roc_auc_score(reverse_labels, reverse_scores))
    var x = array[DType.float32]([2, 1, 1, 0], Shape(4, 1))
    print("descending_auc", auc(x, toy))
    emit_roc("no_negatives", roc_curve([1, 1, 1, 1], toy))
    emit_roc("no_positives", roc_curve([0, 0, 0, 0], toy))
    emit_pr("missing_label_pr", precision_recall_curve(truth, toy, pos_label=2))
    print("one_class_auc", roc_auc_score(["a", "a", "a", "a"], toy))
    print("one_class_ap", average_precision_score([0, 0, 0, 0], toy))
    print("column_scores", roc_auc_score(truth, x), average_precision_score(truth, x))
    var constant = array([0.3, 0.3, 0.3, 0.3], Shape(4))
    emit_roc("constant_roc", roc_curve(truth, constant))
    emit_pr("constant_pr", precision_recall_curve(truth, constant))
    print("constant_scores", roc_auc_score(truth, constant), average_precision_score(truth, constant))
    emit_roc("explicit_multiclass", roc_curve([0, 1, 2, 2], toy, pos_label=2))
    emit_pr("implicit_minus_one", precision_recall_curve([-1, -1, 1, 1], toy))
    var signed = array([2.0, 2.0, -1.0, 1.0], Shape(4))
    print("signed_ap", average_precision_score(truth, toy, sample_weight=signed.view()))

    with assert_raises(contains="ValueError"):
        _ = auc(toy, x.view_with_layout(Shape(3), NDArrayStrides(1), 0))
    with assert_raises(contains="ValueError"):
        _ = auc(toy, x.view_with_layout(Shape(4, 1, 1), NDArrayStrides(1, 1, 1), 0))
    with assert_raises(contains="ValueError"):
        _ = auc(toy, toy.view_with_layout(Shape(1), NDArrayStrides(1), 0))
    with assert_raises(contains="ValueError"):
        _ = auc(array([0.0, 1.0, 0.0, 1.0], Shape(4)), toy)
    with assert_raises(contains="ValueError"):
        _ = roc_curve(strings, toy)
    with assert_raises(contains="ValueError"):
        _ = roc_curve(truth, array([0.0, 1.0, nan[DType.float64](), 0.5], Shape(4)))
    with assert_raises(contains="ValueError"):
        _ = roc_curve(truth, array([0.0, 1.0, inf[DType.float64](), 0.5], Shape(4)))
    with assert_raises(contains="ValueError"):
        _ = precision_recall_curve([0, 1], toy)
    with assert_raises(contains="ValueError"):
        _ = precision_recall_curve(truth, toy, sample_weight=constant.view_with_layout(
            Shape(2, 2), NDArrayStrides(2, 1), 0
        ))
    with assert_raises(contains="ValueError"):
        _ = precision_recall_curve(truth, toy, sample_weight=array([0.0, 0, 0, 0], Shape(4)))
    with assert_raises(contains="ValueError"):
        _ = average_precision_score(truth, toy, pos_label=2)
    with assert_raises(contains="ValueError"):
        _ = average_precision_score(array([0.0, 1.2, 0.0, 1.0], Shape(4)), toy)
    with assert_raises(contains="ValueError"):
        _ = roc_auc_score(truth, toy, max_fpr=0.0)
    with assert_raises(contains="ValueError"):
        _ = roc_auc_score([0, 1, 2, 2], toy)
