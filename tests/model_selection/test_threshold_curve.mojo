from std.math import inf, nan
from std.testing import assert_equal, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.linear_model import LogisticRegression
from moxie.metrics._classification import accuracy_score
from moxie.metrics._confusion import balanced_accuracy_score
from moxie.model_selection import FixedThresholdClassifier
from moxie.model_selection._classification_threshold import _ThresholdCurve, _select_threshold
from moxie.naive_bayes import GaussianNB, StringDomain
from numojo import Item, NDArray, Shape, Strides, array


def emit[dtype: DType](name: String, curve: _ThresholdCurve[dtype]) raises:
    for index in range(curve.thresholds.size):
        print(name, index, curve.thresholds[Item(index)], curve.scores[Item(index)])


comptime Weights = Optional[NDArray[DType.float64]]


def weighted_balanced_accuracy(
    truth: StringTarget, predicted: StringTarget, weights: Weights,
) raises -> Float64:
    return balanced_accuracy_score(truth, predicted, sample_weight=weights)


def accuracy(
    truth: NDArray[DType.int64], predicted: NDArray[DType.int64], weights: Weights,
) raises -> Float64:
    return accuracy_score(truth, predicted, sample_weight=weights)


def probability_case() raises:
    var X = array[DType.float32]([-3, -2, -1, 1, 2, 3], [6, 1])
    var y = StringTarget(["zebra", "zebra", "zebra", "ant", "ant", "ant"])
    var truth = StringTarget(["ant", "ant", "zebra", "ant", "zebra"])
    var weights: Weights = array[DType.float64]([1, 3, 5, 2, 4], [5])
    var model = FixedThresholdClassifier(GaussianNB[StringDomain, DType.float32](), pos_label=String("ant"))
    var probabilities = array[DType.float32]([0, 1, 0.25, 0.75, 0.5, 0.5, 0.75, 0.25, 1, 0], [5, 2])

    with assert_raises(contains="NotFittedError"):
        _ = model._score_response_curve[DType.float32, True](probabilities, 5, truth, weights, weighted_balanced_accuracy)
    _ = model.fit(X, y)
    var curve = model._score_response_curve[DType.float32, True](probabilities, 5, truth, weights, weighted_balanced_accuracy)
    emit("probability", curve)

    var descending = array[DType.float64]([1.5, 0.5000000000000001, 0.5, 0.5, -0.5], [5])
    var grid = descending.view_with_layout(Shape(5), Strides(-1), 4)
    var explicit = model._score_response_curve[DType.float32, True](
        probabilities, grid, truth, weights, weighted_balanced_accuracy,
    )
    descending[Item(0)] = 2.0
    emit("explicit_probability", explicit)

    with assert_raises(contains="finite and ascending"):
        _ = model._score_response_curve[DType.float32, True](
            probabilities, descending, truth, weights, weighted_balanced_accuracy,
        )
    with assert_raises(contains="finite and ascending"):
        var infinite = array[DType.float64]([0.0, inf[DType.float64]()], [2])
        _ = model._score_response_curve[DType.float32, True](
            probabilities, infinite, truth, weights, weighted_balanced_accuracy,
        )
    with assert_raises(contains="nonempty threshold vector"):
        _ = model._score_response_curve[DType.float32, True](
            probabilities, NDArray[DType.float64](Shape(0)), truth, weights, weighted_balanced_accuracy,
        )

    _ = model.set_params(pos_label=String("missing"))
    with assert_raises(contains="pos_label is not a fitted class"):
        _ = model._score_response_curve[DType.float32, True](probabilities, 5, truth, weights, weighted_balanced_accuracy)


def decision_case() raises:
    var X = array[DType.float64]([-3, -2, -1, 1, 2, 3], [6, 1])
    var y = array[DType.int64]([-3, -3, -3, 7, 7, 7], [6])
    var truth = array[DType.int64]([7, -3, 7, 7, -3], [5])
    var model = FixedThresholdClassifier(LogisticRegression(), pos_label=Int64(-3))
    _ = model.fit(X, y)
    var storage = array[DType.float64]([2, 1, 0, -1, -2], [5])
    var decision = storage.view_with_layout(Shape(5), Strides(-1), 4)

    var weights: Weights = None
    var curve = model._score_response_curve[DType.float64, False](decision, 9, truth, weights, accuracy)
    emit("decision", curve)
    var folds: List[_ThresholdCurve[DType.float64]] = [curve^]
    assert_equal(_select_threshold(folds, 9).best_index, 5)

    var constant = array[DType.float64]([0.5, 0.5, 0.5, 0.5, 0.5], [5])
    var cutoffs = array[DType.float32]([-1, -0.5, -0.25, 0], [4])
    var explicit = model._score_response_curve[DType.float64, False](
        constant, cutoffs, truth, weights, accuracy,
    )
    emit("explicit_constant", explicit)
    var explicit_folds = List[_ThresholdCurve[DType.float32]]()
    explicit_folds.append(explicit^)
    assert_equal(_select_threshold(explicit_folds, cutoffs).best_index, 2)

    with assert_raises(contains="rank-one binary decision response"):
        _ = model._score_response_curve[DType.float64, False](
            NDArray[DType.float64](Shape(5, 1)), 9, truth, weights, accuracy,
        )
    with assert_raises(contains="nonempty response"):
        _ = model._score_response_curve[DType.float64, False](
            NDArray[DType.float64](Shape(0)), 9, truth, weights, accuracy,
        )
    storage[Item(2)] = nan[DType.float64]()
    with assert_raises(contains="finite responses"):
        _ = model._score_response_curve[DType.float64, False](decision, 9, truth, weights, accuracy)


def main() raises:
    probability_case()
    decision_case()
