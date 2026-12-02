"""Exercise dense multilabel confusion matrices through the public API."""
from std.math import nan
from std.testing import assert_equal, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.metrics import multilabel_confusion_matrix
from numojo import Item, NDArray, Shape, Strides, array, zeros


def emit[dtype: DType](name: String, cells: NDArray[dtype]) raises:
    assert_equal(cells.ndim, 3)
    assert_equal(cells.shape[1], 2)
    assert_equal(cells.shape[2], 2)
    var line = String(name, " ", cells.shape[0])
    for i in range(cells.shape[0]):
        for row in range(2):
            for column in range(2):
                line += String(" ", cells[Item(i, row, column)])
    print(line)


def main() raises:
    var truth: List[Int] = [0, 1, 2, 0, 1, 2]
    var predicted: List[Int] = [0, 0, 1, 2, 1, 2]
    var order: List[Int] = [2, 9, 0, 2]
    var weight = array[DType.float64]([4, 0, 1.5, 2, -1, 3], [6])
    var counts: NDArray[DType.int64] = multilabel_confusion_matrix(truth, predicted)
    emit("multiclass", counts)
    emit("selected", multilabel_confusion_matrix(truth, predicted, labels=order.copy()))
    var weighted: NDArray[DType.float64] = multilabel_confusion_matrix(
        truth, predicted, labels=order^,
        sample_weight=weight.view_with_layout(Shape(6), Strides(-1), 5),
    )
    emit("weighted", weighted)
    var binary: List[Int] = [0, 1]
    var reversed_binary: List[Int] = [1, 0]
    var unseen: List[Int] = [9]
    var empty = List[Int]()
    emit("no_matches", multilabel_confusion_matrix(binary, reversed_binary))
    emit("absent_only", multilabel_confusion_matrix(truth, predicted, labels=unseen^))
    emit("empty_labels", multilabel_confusion_matrix(truth, predicted, labels=empty.copy()))
    var widened: NDArray[DType.float64] = multilabel_confusion_matrix(
        truth, predicted, sample_weight=None,
    )
    emit("explicit_none", widened)

    var left: List[String] = ["é", "a", "β", "é", "a", "β"]
    var right: List[String] = ["é", "é", "a", "β", "a", "β"]
    var text_order: List[String] = ["β", "a", "absent"]
    emit("strings", multilabel_confusion_matrix(left, right))
    var left_target = StringTarget(left^, 6, 1)
    var right_target = StringTarget(right^)
    emit("string_target", multilabel_confusion_matrix(left_target, right_target))
    emit("weighted_strings", multilabel_confusion_matrix(
        left_target, right_target, labels=text_order^, sample_weight=weight.view(),
    ))

    var large = array[DType.int64]([9223372036854775806, 9223372036854775807], [2])
    var large_pred = array[DType.int64]([9223372036854775806, 9223372036854775806], [2])
    emit("int64_labels", multilabel_confusion_matrix(large, large_pred))
    var float_truth = array[DType.float32]([0, 1, 2, -0.0, 1, 2], [6, 1])
    var float_pred = array[DType.float32]([0, 0, 1, 2, 1, 2], [6])
    var float_labels: List[Float32] = [2, -0.0]
    emit("float_column", multilabel_confusion_matrix(
        float_truth, float_pred, labels=float_labels^,
    ))

    var indicator = array[DType.int64]([1, 0, 1, 0, 1, 0, 1, 1, 0], [3, 3])
    var estimates = array[DType.int64]([1, 0, 0, 0, 1, 1, 0, 0, 1], [3, 3])
    var strided = indicator.view_with_layout(Shape(3, 3), Strides(-3, -1), 8)
    var row_weights = array[DType.float64]([2.5, -0.5, 0], [3])
    var columns: List[Int64] = [2, 0, 2]
    var no_columns = List[Int64]()
    emit("indicators", multilabel_confusion_matrix(indicator, estimates))
    emit("samplewise", multilabel_confusion_matrix(indicator, estimates, samplewise=True))
    emit("weighted_indicators", multilabel_confusion_matrix(
        strided, estimates, labels=columns.copy(), sample_weight=row_weights.view(),
    ))
    emit("weighted_samplewise", multilabel_confusion_matrix(
        strided, estimates, labels=columns^, samplewise=True, sample_weight=row_weights.view(),
    ))
    emit("no_columns", multilabel_confusion_matrix(indicator, estimates, labels=no_columns.copy()))
    emit("empty_samplewise", multilabel_confusion_matrix(
        indicator, estimates, labels=no_columns^, samplewise=True,
    ))

    with assert_raises(contains="at least one sample"):
        _ = multilabel_confusion_matrix(empty, empty)
    with assert_raises(contains="inconsistent"):
        _ = multilabel_confusion_matrix(truth, binary)
    with assert_raises(contains="requires multilabel"):
        _ = multilabel_confusion_matrix(truth, predicted, samplewise=True)
    with assert_raises(contains="matching multilabel indicators"):
        _ = multilabel_confusion_matrix(indicator, large)
    var short = array[DType.int64]([1, 0, 0, 1, 1, 0], [3, 2])
    with assert_raises(contains="same number of columns"):
        _ = multilabel_confusion_matrix(indicator, short)
    var invalid_columns: List[Int64] = [-1]
    with assert_raises(contains="valid column indices"):
        _ = multilabel_confusion_matrix(indicator, estimates, labels=invalid_columns^)
    invalid_columns = [3]
    with assert_raises(contains="valid column indices"):
        _ = multilabel_confusion_matrix(indicator, estimates, labels=invalid_columns^)
    with assert_raises(contains="must be a vector"):
        _ = multilabel_confusion_matrix(indicator, estimates, sample_weight=weight.view())
    with assert_raises(contains="must be a vector"):
        _ = multilabel_confusion_matrix(
            indicator, estimates, sample_weight=zeros[DType.float64](Shape(3, 1)),
        )
    with assert_raises(contains="nonzero"):
        _ = multilabel_confusion_matrix(
            indicator, estimates, sample_weight=zeros[DType.float64](Shape(3)),
        )
    var invalid_weight = array[DType.float64]([1, nan[DType.float64](), 2], [3])
    with assert_raises(contains="must be finite"):
        _ = multilabel_confusion_matrix(indicator, estimates, sample_weight=invalid_weight^)
    var continuous = array[DType.float64]([0.5, 1.5], [2])
    with assert_raises(contains="expected binary or multiclass"):
        _ = multilabel_confusion_matrix(continuous, continuous)
