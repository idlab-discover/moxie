"""Dense Jaccard contracts and values for the pinned sklearn oracle."""
from std.math import nan
from std.testing import assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.metrics import jaccard_score, jaccard_score_raw
from numojo import Shape, Strides, array


def emit(name: String, scores: List[Float64]):
    var line = name.copy()
    for score in scores:
        line += " " + String(score)
    print(line)


def single_label_cases() raises:
    var truth: List[Int] = [0, 1, 2, 2, 0, 3]
    var predicted: List[Int] = [0, 2, 1, 0, 0, 2]
    var labels: List[Int] = [3, 0, 4, 2, 0]
    var backing = array[DType.float64]([-0.25, 0, 4.25, 2, 1, 0.5], [6])
    var weights = backing.view_with_layout(Shape(6), Strides(-1), 5)
    emit("selected", jaccard_score_raw(
        truth, predicted, labels=labels.copy(), sample_weight=weights.view(), zero_division=1.0,
    ))
    for average in ["micro", "macro", "weighted"]:
        print("selected_" + average, jaccard_score(
            truth, predicted, labels=labels.copy(), average=average,
            sample_weight=weights.view(), zero_division=1.0,
        ))
    emit("ordered", jaccard_score_raw(truth, predicted))
    emit("empty", jaccard_score_raw(truth, predicted, labels=List[Int]()))

    var binary: List[Int] = [0, 1, 1, 0, 1, 1]
    var estimates: List[Int] = [0, 0, 1, 1, 1, 0]
    print("binary", jaccard_score(binary, estimates, sample_weight=weights.view()))
    print("positive_zero", jaccard_score(
        binary, estimates, labels=List[Int]([99]), pos_label=0, sample_weight=weights.view(),
    ))
    print("ignored_positive", jaccard_score(binary, estimates, average="micro", pos_label=0))
    var one: List[Int] = [0, 0]
    print("undefined_binary", jaccard_score(one, one))
    print("fallback_binary", jaccard_score(one, one, zero_division=1.0))

    var left: List[String] = ["Ω", "cat", "Ω", "cat"]
    var right: List[String] = ["cat", "cat", "Ω", "Ω"]
    var column = StringTarget(left, 4, 1)
    var vector = StringTarget(right)
    print("strings_binary", jaccard_score(column, vector, pos_label="Ω"))
    print("strings_weighted", jaccard_score(left, right, average="weighted"))
    emit("strings_selected", jaccard_score_raw(
        column, vector, labels=List[String](["Ω", "absent", "cat"]), zero_division=1.0,
    ))
    emit("strings_ordered", jaccard_score_raw(left, right))

    var numbers = array[DType.float32]([0, 1, 2, 0], [4, 1])
    var estimates32 = array[DType.float32]([0, 1, 0, 2], [4])
    print("numeric_column", jaccard_score(numbers, estimates32, average="macro"))

    with assert_raises(contains="binary averaging"):
        _ = jaccard_score(truth, predicted)
    with assert_raises(contains="pos_label"):
        _ = jaccard_score(binary, estimates, pos_label=2)
    with assert_raises(contains="samples averaging"):
        _ = jaccard_score(binary, estimates, average="samples")
    with assert_raises(contains="average must"):
        _ = jaccard_score(binary, estimates, average="invalid")
    with assert_raises(contains="zero_division"):
        _ = jaccard_score_raw(binary, estimates, zero_division=nan[DType.float64]())
    with assert_raises(contains="average weights sum to zero"):
        _ = jaccard_score(
            List[Int]([0, 1]), List[Int]([1, 1]), average="weighted",
            sample_weight=array[DType.float64]([1, -1], [2]), zero_division=1.0,
        )


def multilabel_cases() raises:
    var truth = array[DType.int64]([1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0], [4, 3])
    var predicted = array[DType.int64]([1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1], [4, 3])
    var weights = array[DType.float64]([2, 1, 0, 3], [4])
    var columns: List[Int64] = [2, 0]
    for average in ["micro", "macro", "weighted", "samples"]:
        print("multilabel_" + average, jaccard_score(
            truth, predicted, average=average, sample_weight=weights.view(), zero_division=1.0,
        ))
    emit("multilabel_selected", jaccard_score_raw(
        truth, predicted, labels=columns.copy(), sample_weight=weights.view(),
    ))
    print("samples_selected", jaccard_score(
        truth, predicted, average="samples", labels=columns^,
    ))
    var zeros = array[DType.int64]([0, 0, 0, 0], [2, 2])
    print("zero_support", jaccard_score(zeros, zeros, average="weighted", zero_division=1.0))

    with assert_raises(contains="binary averaging"):
        _ = jaccard_score(truth, predicted)
    with assert_raises(contains="valid column indices"):
        var invalid: List[Int64] = [3]
        _ = jaccard_score_raw(truth, predicted, labels=invalid^)
    with assert_raises(contains="average weights sum to zero"):
        _ = jaccard_score(
            truth, predicted, average="samples", zero_division=0.0,
            sample_weight=array[DType.float64]([1, 0, -2, 1], [4]),
        )
    with assert_raises(contains="nonzero value"):
        _ = jaccard_score_raw(zeros, zeros, sample_weight=array[DType.float64]([0, 0], [2]))


def main() raises:
    single_label_cases()
    multilabel_cases()
