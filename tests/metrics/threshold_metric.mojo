"""Exercise the typed metric callback on dense score thresholds."""

from std.math import inf, nan
from std.testing import assert_equal, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.metrics import ThresholdMetric, accuracy_score, metric_at_thresholds
from numojo import Item, NDArray, NDArrayStrides, Shape, array

comptime Labels = NDArray[DType.int64]
comptime Dense = NDArray[DType.float64]
comptime Weights = Optional[Dense]
comptime Pair = Tuple[Float64, Float64]


def accuracy(y: Labels, prediction: Labels, weights: Weights) raises -> Float64:
    return accuracy_score(y, prediction, sample_weight=weights)


def emit_thresholds[dtype: DType](name: String, thresholds: NDArray[dtype]) raises:
    assert_equal(thresholds.ndim, 1)
    print(name + "_thresholds", end="")
    for i in range(thresholds.size):
        print(" ", Float64(thresholds[Item(i)]), sep="", end="")
    print()


def emit_scalar[dtype: DType](
    name: String, curve: ThresholdMetric[dtype, Float64],
) raises:
    assert_equal(len(curve.metric_values), curve.thresholds.size)
    emit_thresholds(name, curve.thresholds)
    print(name + "_values", end="")
    for value in curve.metric_values:
        print(" ", value, sep="", end="")
    print()


def emit_pair[dtype: DType](name: String, curve: ThresholdMetric[dtype, Pair]) raises:
    assert_equal(len(curve.metric_values), curve.thresholds.size)
    emit_thresholds(name, curve.thresholds)
    print(name + "_values", end="")
    for value in curve.metric_values:
        print(" ", value[0], " ", value[1], sep="", end="")
    print()


def ordered_values(truth: Dense, prediction: Dense, weights: Weights) raises -> Pair:
    assert_equal(truth.ndim, 1)
    assert_equal(prediction.ndim, 1)
    assert_equal(truth.size, prediction.size)
    ref sorted_weights = weights.value()
    assert_equal(sorted_weights.ndim, 1)
    assert_equal(sorted_weights.size, truth.size)
    var label_code: Float64 = 0
    var positives: Float64 = 0
    for row in range(truth.size):
        var index = Item(row)
        label_code = 10 * label_code + truth[index]
        positives += prediction[index] * sorted_weights[index]
    return (label_code, positives)


def string_accuracy(
    truth: List[String], prediction: Labels, weights: Weights,
) raises -> Float64:
    var actual = List[Int](capacity=len(truth))
    var predicted = List[Int](capacity=len(truth))
    for row in range(len(truth)):
        actual.append(Int(truth[row] == "β"))
        predicted.append(Int(prediction[Item(row)]))
    return accuracy_score(actual, predicted, sample_weight=weights)


def count_positives(
    truth: List[Int], prediction: Labels, weights: Weights,
) raises -> Int:
    assert_equal(len(truth), prediction.size)
    assert_equal(Bool(weights), False)
    var count = 0
    for row in range(prediction.size):
        count += Int(prediction[Item(row)])
    return count


def fail(y: Labels, prediction: Labels, weights: Weights) raises -> Float64:
    raise Error("callback failed")


def main() raises:
    var truth = array[DType.int64]([0, 0, 1, 1, 1], [5, 1])
    var scores = array[DType.float64]([0.1, 0.6, 0.4, 0.9, 0.4], [5])
    emit_scalar("accuracy", metric_at_thresholds(truth, scores, accuracy))

    var normalize = False
    def correct_count(y: Labels, prediction: Labels, weights: Weights) raises {
        normalize
    } -> Float64:
        return accuracy_score(y, prediction, normalize=normalize, sample_weight=weights)

    var weights = array[DType.float64]([1, 2, 1, 0, 2], [5])
    emit_scalar("count", metric_at_thresholds(
        truth, scores, correct_count, sample_weight=weights.view(),
    ))
    var score_owner = array[DType.float32]([0.25, 0.5, 0.5, 1, 0.75], [5])
    var score_view = score_owner.view_with_layout(Shape(5, 1), NDArrayStrides(-1, 1), 4)
    var target_owner = array[DType.float64]([4.5, 3, 2, 1, 0], [5])
    var target_view = target_owner.view_with_layout(
        Shape(5, 1), NDArrayStrides(-1, 1), 4,
    )
    var weight_owner = array[DType.float64]([1, -0.5, 2, 0, 1], [5])
    var weight_view = weight_owner.view_with_layout(
        Shape(5, 1), NDArrayStrides(-1, 1), 4,
    )
    var pair: ThresholdMetric[DType.float32, Pair] = metric_at_thresholds(
        target_view, score_view, ordered_values, sample_weight=weight_view^,
    )
    emit_pair("ordered", pair)
    assert_equal(target_owner[Item(0)], 4.5)
    assert_equal(score_owner[Item(0)], Float32(0.25))
    assert_equal(weight_owner[Item(0)], 1.0)

    var names: List[String] = ["a", "a", "β", "β", "β"]
    emit_scalar("strings", metric_at_thresholds(names, scores, string_accuracy))
    var target = StringTarget(names^, 5, 1)
    emit_scalar("string_target", metric_at_thresholds(
        target, scores, string_accuracy, sample_weight=weights.view(),
    ))
    var int_curve: ThresholdMetric[DType.float64, Int] = metric_at_thresholds(
        [0, 0, 1, 1, 1], scores, count_positives,
    )
    emit_thresholds("list", int_curve.thresholds)
    assert_equal(len(int_curve.metric_values), int_curve.thresholds.size)
    print("list_values", end="")
    for value in int_curve.metric_values:
        print(" ", value, sep="", end="")
    print()
    emit_scalar("single", metric_at_thresholds(
        array[DType.int64]([1], [1]), array[DType.float64]([0.5], [1]), accuracy,
    ))

    with assert_raises(contains="callback failed"):
        _ = metric_at_thresholds(truth, scores, fail)
    with assert_raises(contains="inconsistent numbers of samples"):
        _ = metric_at_thresholds(array[DType.int64]([0], [1]), scores, accuracy)
    with assert_raises(contains="at least one sample"):
        _ = metric_at_thresholds(Labels(Shape(0)), Dense(Shape(0)), accuracy)
    with assert_raises(contains="expected a vector"):
        _ = metric_at_thresholds(truth, Dense(Shape(5, 2)), accuracy)
    with assert_raises(contains="y_score must be finite"):
        _ = metric_at_thresholds(
            truth,
            array[DType.float64]([0, 1, nan[DType.float64](), 1, 0], [5]),
            accuracy,
        )
    with assert_raises(contains="y_true must be finite"):
        _ = metric_at_thresholds(
            array[DType.float64]([0, inf[DType.float64](), 1, 1, 0], [5]),
            scores, ordered_values, sample_weight=weights.view(),
        )
    with assert_raises(contains="sample_weight must be finite"):
        _ = metric_at_thresholds(
            truth, scores, accuracy,
            sample_weight=array[DType.float64]([0, 1, inf[DType.float64](), 1, 0], [5]),
        )
    with assert_raises(contains="must contain a nonzero"):
        _ = metric_at_thresholds(
            truth, scores, accuracy,
            sample_weight=array[DType.float64]([0, 0, 0, 0, 0], [5, 1]),
        )
    with assert_raises(contains="one value per sample"):
        _ = metric_at_thresholds(
            truth, scores, accuracy, sample_weight=array[DType.float64]([1], [1]),
        )
    with assert_raises(contains="one label per sample"):
        _ = metric_at_thresholds(
            StringTarget(["a", "b"], 1, 2), scores, string_accuracy,
        )
