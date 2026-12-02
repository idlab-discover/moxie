"""Dense classification counts at observed score thresholds."""

from std.math import inf, nan
from std.testing import assert_equal, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.metrics import ThresholdConfusionMatrix, confusion_matrix_at_thresholds
from numojo import Item, NDArray, NDArrayStrides, Shape, array


def emit_vector[dtype: DType](
    name: String, values: NDArray[dtype], length: Int
) raises:
    assert_equal(values.ndim, 1)
    assert_equal(values.size, length)
    print(name, end="")
    for i in range(length):
        print(" ", Float64(values[Item(i)]), sep="", end="")
    print()


def emit[score_dtype: DType, count_dtype: DType](
    name: String, curve: ThresholdConfusionMatrix[score_dtype, count_dtype]
) raises:
    var length = curve.thresholds.size
    emit_vector(name + "_tns", curve.tns, length)
    emit_vector(name + "_fps", curve.fps, length)
    emit_vector(name + "_fns", curve.fns, length)
    emit_vector(name + "_tps", curve.tps, length)
    emit_vector(name + "_thresholds", curve.thresholds, length)


def main() raises:
    var truth = array[DType.int64]([0, 0, 1, 1], [4, 1])
    var scores = array[DType.float64]([0.1, 0.4, 0.35, 0.8], [4])
    emit("binary", confusion_matrix_at_thresholds(truth, scores))
    emit("one_class", confusion_matrix_at_thresholds([-1, -1, -1, -1], scores))
    emit(
        "absent_label",
        confusion_matrix_at_thresholds([0, 0, 1, 1], scores, pos_label=2),
    )
    var multiclass = array[DType.float64]([0, 2, 1, 2], [4])
    emit(
        "multiclass", confusion_matrix_at_thresholds(multiclass, scores, pos_label=2.0),
    )

    var backing = array[DType.float32]([0.1, 0.4, 0.4, 0.8], [4])
    var reversed_scores = backing.view_with_layout(
        Shape(4, 1), NDArrayStrides(-1, 1), 3,
    )
    var weights = array[DType.float64]([0, 2.25, -0.5, 1.25], [4])
    var reversed_weights = weights.view_with_layout(Shape(4), NDArrayStrides(-1), 3)
    var labels: List[String] = ["a", "β", "a", "β"]
    var unweighted: ThresholdConfusionMatrix[DType.float32, DType.float32] = (
        confusion_matrix_at_thresholds(labels, reversed_scores, pos_label="β")
    )
    emit("float32", unweighted)
    var weighted: ThresholdConfusionMatrix[DType.float32, DType.float64] = (
        confusion_matrix_at_thresholds(
            labels, reversed_scores, pos_label="β", sample_weight=reversed_weights^,
        )
    )
    emit("weighted_float32", weighted)
    var column = StringTarget(labels^, 4, 1)
    emit("string_target", confusion_matrix_at_thresholds(column, scores, pos_label="a"))
    emit("weighted_string_target", confusion_matrix_at_thresholds(
        column, scores, pos_label="a", sample_weight=weights.view(),
    ))
    var explicit_none: ThresholdConfusionMatrix[DType.float32, DType.float64] = (
        confusion_matrix_at_thresholds(truth, backing, sample_weight=None)
    )
    emit("explicit_none", explicit_none)
    emit("stable_ties", confusion_matrix_at_thresholds(
        [0, 1, 1, 1, 0],
        array[DType.float64]([0.9, 0.8, 0.8, 0.8, 0.1], [5]),
        sample_weight=array[DType.float64]([1, 1e16, -1e16, 1, 3], [5]),
    ))

    with assert_raises():
        _ = confusion_matrix_at_thresholds(multiclass, scores)
    with assert_raises():
        _ = confusion_matrix_at_thresholds(column, scores)
    with assert_raises():
        _ = confusion_matrix_at_thresholds([0, 1], scores)
    with assert_raises():
        _ = confusion_matrix_at_thresholds(
            truth, array[DType.float64]([0, 0, 0, 0], [2, 2]),
        )
    with assert_raises():
        _ = confusion_matrix_at_thresholds(
            truth, array[DType.float64]([0, 1, nan[DType.float64](), 1], [4]),
        )
    with assert_raises():
        _ = confusion_matrix_at_thresholds(
            truth, scores, sample_weight=array[DType.float64]([0, 0, 0, 0], [4]),
        )
    with assert_raises():
        _ = confusion_matrix_at_thresholds(
            truth, scores, sample_weight=array[DType.float64]([1, 1, 1], [3]),
        )
    with assert_raises():
        _ = confusion_matrix_at_thresholds(
            truth, scores,
            sample_weight=array[DType.float64]([1, 1, inf[DType.float64](), 1], [4]),
        )
    with assert_raises():
        _ = confusion_matrix_at_thresholds(
            array[DType.float64]([0, 0.5, 1, 2], [4]), scores, pos_label=1.0,
        )
    with assert_raises():
        _ = confusion_matrix_at_thresholds(
            List[Int](), NDArray[DType.float64](Shape(0)), pos_label=1,
        )
    with assert_raises():
        _ = confusion_matrix_at_thresholds(
            StringTarget(["a", "b", "a", "b"], 2, 2), scores,
            pos_label="a",
        )
