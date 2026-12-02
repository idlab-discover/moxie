"""Dense ranking curves, scores and input validation."""

from std.math import inf, nan
from std.testing import assert_equal, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.metrics import DetCurve, PrecisionRecallCurve, RocCurve
from moxie.metrics import auc, average_precision_score, average_precision_score_raw
from moxie.metrics import det_curve, precision_recall_curve
from moxie.metrics import roc_auc_score, roc_auc_score_raw, roc_curve, top_k_accuracy_score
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


def emit_det(name: String, curve: DetCurve) raises:
    emit(name + "_fpr", curve.fpr)
    emit(name + "_fnr", curve.fnr)
    emit(name + "_thresholds", curve.thresholds)


def check_new_ranking() raises:
    var truth: List[Int] = [0, 0, 1, 1]
    var scores = array([0.1, 0.4, 0.35, 0.8], Shape(4))
    var constant = array[DType.float32]([0.25, 0.25, 0.25, 0.25], Shape(4))
    var perfect = array([0.0, 0.0, 1.0, 1.0], Shape(4))
    var weighted = array([1.5, 0.5, 1, 2, 1, 2, 0], Shape(7))
    var ties = array([0.8, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2], Shape(7, 1))
    var binary = array[DType.float32]([1, 0, -0.0, 0, 0, 1, 1], Shape(7))
    var strings: List[String] = ["no", "no", "yes", "yes"]
    var string_target = StringTarget(strings.copy(), 4, 1)
    emit_det("toy_det", det_curve(truth, scores))
    emit_det("constant_det", det_curve(truth, constant))
    emit_det("perfect_det", det_curve(truth, perfect))
    emit_det("strings_det", det_curve(string_target, scores, pos_label="no"))
    emit_det("weighted_det", det_curve(binary, ties, sample_weight=weighted.view()))
    emit_det("pruned_det", det_curve(
        binary, ties, sample_weight=weighted.view(), drop_intermediate=True,
    ))
    emit_det("signed_det", det_curve(
        truth, scores, sample_weight=array([2.0, 2.0, -1.0, 2.0], Shape(4)),
    ))
    emit_det("empty_det", det_curve(
        truth, scores, sample_weight=array([-1.0, -1.0, -1.0, -1.0], Shape(4)),
    ))
    emit_det("zero_class_det", det_curve(
        truth, scores, sample_weight=array([1.0, 1.0, 0.0, 0.0], Shape(4)),
    ))

    var boundaries = array[DType.float32]([0.5, 0.6, 0.5, 1.0], Shape(4, 1))
    var decisions = array([0.0, -0.6, 0.0, 1.0], Shape(4))
    print(
        "top_binary", top_k_accuracy_score(truth, boundaries, k=1),
        top_k_accuracy_score(truth, decisions, k=1),
    )
    print("top_binary_all", top_k_accuracy_score(truth, boundaries))
    var binary_order: List[Int] = [0, 1]
    print("top_known_binary", top_k_accuracy_score(
        [0, 0, 0, 0], boundaries, k=1, labels=binary_order^,
    ))
    var missing_weight = array([1.0, nan[DType.float64](), 1.0, 1.0], Shape(4))
    print(
        "top_nan_weight",
        top_k_accuracy_score(truth, boundaries, k=1, sample_weight=missing_weight.view()),
        top_k_accuracy_score(
            truth, boundaries, k=1, normalize=False, sample_weight=missing_weight.view()
        ),
    )

    var matrix = array[DType.float32](
        [0.4, 0.4, 0.4, 0.3, 0.4, 0.3, 0.1, 0.4, 0.4, 0.7, 0.2, 0.1],
        Shape(4, 3),
    )
    var reversed = matrix.view_with_layout(Shape(4, 3), NDArrayStrides(3, -1), 2)
    var multi = array[DType.int64]([0, 1, 2, 2], Shape(4, 1))
    var weights = array([1.0, 2.0, 3.0, 4.0], Shape(4))
    var zeros = array([0.0, 0, 0, 0], Shape(4))
    print(
        "top_multi", top_k_accuracy_score(multi, matrix, k=1),
        top_k_accuracy_score(multi, matrix),
        top_k_accuracy_score(multi, reversed, sample_weight=weights.view()),
        top_k_accuracy_score(multi, matrix, normalize=False, sample_weight=weights.view()),
        top_k_accuracy_score(multi, matrix, normalize=False, sample_weight=zeros.view()),
    )
    print("top_multi_all", top_k_accuracy_score(multi, matrix, k=4))
    var string_order: List[String] = ["maybe", "no", "yes"]
    print("top_missing_string", top_k_accuracy_score(
        string_target, reversed, labels=string_order^,
        sample_weight=weights.view(),
    ))
    var floats = array[DType.float32]([-0.0, 1.0, 1.0, 0.0], Shape(4))
    var float_order: List[Float32] = [-0.0, 1.0, 2.0]
    print("top_signed_zero_labels", top_k_accuracy_score(floats, matrix, labels=float_order^))

    with assert_raises(contains="ValueError"):
        _ = det_curve([0, 0, 0, 0], scores)
    with assert_raises(contains="ValueError"):
        _ = det_curve([0, 1, 2, 2], scores, pos_label=2)
    with assert_raises(contains="ValueError"):
        _ = det_curve(strings, scores)
    with assert_raises(contains="ValueError"):
        _ = det_curve(truth, scores, sample_weight=zeros.view())
    with assert_raises(contains="ValueError"):
        _ = top_k_accuracy_score(truth, scores, k=0)
    with assert_raises(contains="ValueError"):
        _ = top_k_accuracy_score([0, 0, 0, 0], scores, k=1)
    with assert_raises(contains="ValueError"):
        _ = top_k_accuracy_score(truth, matrix)
    with assert_raises(contains="ValueError"):
        var unordered: List[Int64] = [0, 2, 1]
        _ = top_k_accuracy_score(multi, matrix, labels=unordered^)
    with assert_raises(contains="ValueError"):
        var duplicate: List[Int64] = [0, 0, 2]
        _ = top_k_accuracy_score(multi, matrix, labels=duplicate^)
    with assert_raises(contains="ValueError"):
        var incomplete: List[Int64] = [0, 1, 3]
        _ = top_k_accuracy_score(multi, matrix, labels=incomplete^)
    with assert_raises(contains="ValueError"):
        _ = top_k_accuracy_score([0, 1], scores, k=1)
    with assert_raises(contains="ValueError"):
        _ = top_k_accuracy_score(truth, scores, sample_weight=ties.view())
    with assert_raises(contains="ValueError"):
        var invalid = matrix.copy()
        invalid[Item(3, 0)] = nan[DType.float32]()
        _ = top_k_accuracy_score(multi, invalid)
    with assert_raises(contains="ZeroDivisionError"):
        _ = top_k_accuracy_score(truth, scores, k=1, sample_weight=zeros.view())


def check_multiclass_auc() raises:
    var scores = array[DType.float32](
        [0.5, 0.25, 0.25, 0.5, 0.25, 0.25, 0.25, 0.5, 0.25,
         0.125, 0.75, 0.125, 0.25, 0.5, 0.25, 0.125, 0.375, 0.5],
        Shape(6, 3),
    )
    var target = array[DType.int64]([10, 10, 20, 30, 20, 10], Shape(6, 1))
    var weights = array([1.0, 0, 3, 4, 3, 5], Shape(6))
    var reversed = scores.view_with_layout(Shape(6, 3), NDArrayStrides(3, -1), 2)
    print(
        "multi_auc",
        roc_auc_score(target, scores, multi_class="ovr"),
        roc_auc_score(target, scores, multi_class="ovr", average="weighted"),
        roc_auc_score(target, scores, multi_class="ovr", average="micro"),
        roc_auc_score(target, scores, multi_class="ovo"),
        roc_auc_score(target, scores, multi_class="ovo", average="weighted"),
        roc_auc_score(target, reversed, multi_class="ovo", max_fpr=1.0),
    )
    emit("multi_auc_raw", roc_auc_score_raw(target, scores))
    print(
        "multi_auc_weighted",
        roc_auc_score(target, scores, multi_class="ovr", sample_weight=weights.view()),
        roc_auc_score(
            target, scores, multi_class="ovr", average="weighted",
            sample_weight=weights.view(),
        ),
        roc_auc_score(
            target, scores, multi_class="ovr", average="micro",
            sample_weight=weights.view(),
        ),
    )
    var zeros = array([0.0, 0, 0, 0, 0, 0], Shape(6))
    print("multi_auc_zero_support", roc_auc_score(
        target, scores, multi_class="ovr", average="weighted", sample_weight=zeros.view(),
    ))
    var strings = StringTarget(["a", "a", "c", "c", "c", "a"], 6, 1)
    var names: List[String] = ["a", "b", "c"]
    emit("multi_auc_missing_raw", roc_auc_score_raw(
        strings, scores, labels=names.copy(), sample_weight=weights.view(),
    ))
    print(
        "multi_auc_missing",
        roc_auc_score(strings, scores, labels=names.copy(), multi_class="ovr"),
        roc_auc_score(
            strings, scores, labels=names.copy(), multi_class="ovr", average="weighted",
            sample_weight=weights.view(),
        ),
        roc_auc_score(strings, scores, labels=names.copy(), multi_class="ovr", average="micro"),
        roc_auc_score(strings, scores, labels=names.copy(), multi_class="ovo"),
    )
    var single: List[String] = ["a", "a", "a", "a", "a", "a"]
    print("multi_auc_no_pairs", roc_auc_score(
        single, scores, labels=names.copy(), multi_class="ovo",
    ))
    with assert_raises(contains="ZeroDivisionError"):
        _ = roc_auc_score(
            single, scores, labels=names.copy(), multi_class="ovo", average="weighted",
        )
    var floats = array[DType.float32]([-0.0, 0, 1, 2, 1, 0], Shape(6))
    var float_order: List[Float32] = [-0.0, 1, 2]
    emit("multi_auc_zero_labels", roc_auc_score_raw(floats, scores, labels=float_order^))
    var list_labels: List[Int] = [10, 10, 20, 30, 20, 10]
    emit("multi_auc_list", roc_auc_score_raw(list_labels, scores))

    with assert_raises(contains="ValueError"):
        _ = roc_auc_score(target, scores)
    with assert_raises(contains="ValueError"):
        _ = roc_auc_score(target, scores, multi_class="ovr", max_fpr=0.5)
    with assert_raises(contains="ValueError"):
        _ = roc_auc_score(target, scores, multi_class="ovo", sample_weight=weights.view())
    with assert_raises(contains="ValueError"):
        _ = roc_auc_score(target, scores, multi_class="ovo", average="micro")
    with assert_raises(contains="ValueError"):
        _ = roc_auc_score(target, scores, multi_class="ovr", average="samples")
    with assert_raises(contains="ValueError"):
        _ = roc_auc_score(strings, scores, multi_class="ovr")
    with assert_raises(contains="ValueError"):
        var unordered: List[Int64] = [20, 10, 30]
        _ = roc_auc_score_raw(target, scores, labels=unordered^)
    with assert_raises(contains="ValueError"):
        var duplicate: List[Int64] = [10, 20, 20]
        _ = roc_auc_score_raw(target, scores, labels=duplicate^)
    with assert_raises(contains="ValueError"):
        var missing: List[Int64] = [10, 20, 40]
        _ = roc_auc_score_raw(target, scores, labels=missing^)
    with assert_raises(contains="ValueError"):
        _ = roc_auc_score([10, 20, 30], scores, multi_class="ovr")
    with assert_raises(contains="ValueError"):
        var invalid = scores.copy()
        invalid[Item(0, 0)] = 0.75
        _ = roc_auc_score_raw(target, invalid)
    with assert_raises(contains="ValueError"):
        var invalid = scores.copy()
        invalid[Item(0, 0)] = inf[DType.float32]()
        _ = roc_auc_score_raw(target, invalid)
    with assert_raises(contains="ValueError"):
        _ = roc_auc_score(target, scores, multi_class="ovr", sample_weight=zeros.view())
    with assert_raises(contains="ValueError"):
        _ = roc_auc_score_raw(
            target, scores, sample_weight=zeros.view_with_layout(Shape(5), NDArrayStrides(1), 0),
        )


def check_multiclass_ap() raises:
    var backing = array[DType.float32](
        [2, 2, -3, 99, 1, 1, 0, 99, -5, 3, 3, 99, 2, -4, 3, 99, 5, 4, 3, 99],
        Shape(5, 4),
    )
    var scores = backing.view_with_layout(Shape(5, 3), NDArrayStrides(-4, 1), 16)
    var labels: List[Int] = [4, -3, 4, 8, -3]
    var truth = array[DType.int64]([4, -3, 4, 8, -3], Shape(5, 1))
    var strings: List[String] = ["oak", "elm", "oak", "pine", "elm"]
    var string_target = StringTarget(strings.copy(), 5, 1)
    var weights = array([1.0, 0.5, 4, 3, 0], Shape(5))
    print(
        "multiclass_ap_averages",
        average_precision_score(truth, scores, pos_label=Int64(1), sample_weight=weights.view()),
        average_precision_score(labels, scores, average="weighted", sample_weight=weights.view()),
        average_precision_score(string_target, scores, average="micro", sample_weight=weights.view()),
        average_precision_score(strings, scores, average="samples", sample_weight=weights.view()),
    )
    emit("multiclass_ap_raw", average_precision_score_raw(truth, scores))
    emit("multiclass_ap_list_raw", average_precision_score_raw(labels, scores))
    emit("multiclass_ap_strings_raw", average_precision_score_raw(string_target, scores))
    emit(
        "multiclass_ap_weighted_raw",
        average_precision_score_raw(strings, scores, sample_weight=weights.view()),
    )
    var zero_support = array([1.0, 1, 1, 0, 1], Shape(5))
    print("multiclass_ap_zero_support", average_precision_score(
        truth, scores, average="weighted", sample_weight=zero_support.view(),
    ))

    with assert_raises(contains="ValueError"):
        _ = average_precision_score(labels, scores, pos_label=4)
    with assert_raises(contains="ValueError"):
        _ = average_precision_score(strings, scores, pos_label="elm")
    with assert_raises(contains="ValueError"):
        _ = average_precision_score([4, -3, 4, 4, -3], scores)
    with assert_raises(contains="ValueError"):
        _ = average_precision_score_raw(labels, backing)
    with assert_raises(contains="ValueError"):
        _ = average_precision_score_raw([4, -3, 8], scores)
    with assert_raises(contains="ValueError"):
        _ = average_precision_score(labels, scores, average="binary")
    with assert_raises(contains="ValueError"):
        _ = average_precision_score(labels, scores, sample_weight=array([1.0], Shape(1)))
    with assert_raises(contains="ValueError"):
        _ = average_precision_score_raw([0, 1, 2], array(
            [1.0, 0, 0, 0, nan[DType.float64](), 0, 0, 0, 1], Shape(3, 3),
        ))
    with assert_raises(contains="ZeroDivisionError"):
        _ = average_precision_score(
            truth, scores, average="samples",
            sample_weight=array([1.0, -1, 0, 0, 0], Shape(5)),
        )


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
    check_new_ranking()
    check_multiclass_auc()
    check_multiclass_ap()
