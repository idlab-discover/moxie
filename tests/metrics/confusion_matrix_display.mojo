"""Compare native heatmap data and class labels with the pinned display."""

from std.math import nan
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.metrics import ConfusionMatrixDisplay
from moxie.naive_bayes import GaussianNB, IntListDomain, NumericDomain, StringDomain
from numojo import Item, NDArray, NDArrayStrides, Shape, zeros


def _vector[dtype: DType](values: List[Scalar[dtype]]) raises -> NDArray[dtype]:
    var result = zeros[dtype](Shape(len(values)))
    for row in range(len(values)):
        result[Item(row)] = values[row]
    return result^


def _save[dtype: DType](
    display: ConfusionMatrixDisplay[dtype], root: String, name: String,
) raises:
    display.figure_.value().savefig(root + "/" + name + ".svg")


def main() raises:
    var root = String(argv()[1])
    var truth = List[Int]([2, 0, 2, 2, 0, 1])
    var prediction = List[Int]([0, 0, 2, 2, 0, 2])
    var display = ConfusionMatrixDisplay.from_predictions(truth, prediction)
    assert_equal(display.confusion_matrix[Item(2, 2)], Int64(2))
    _save(display, root, "counts")

    var weights_owner = _vector[DType.float64]([0.5, 1, 0, 1, 1.5, 3])
    var weights = weights_owner.view_with_layout(Shape(6), NDArrayStrides(-1), offset=5)
    var labels = List[Int]([2, 0, 3, 1])
    var names = List[String](["dog & cat", "m<ouse>", "🦉", "quote'\""])
    var weighted = ConfusionMatrixDisplay[DType.float64].from_predictions(
        truth, prediction, labels=labels^, display_labels=names.copy(),
        normalize="true", sample_weight=weights.view(), xticks_rotation="vertical",
    )
    names[0] = "different"
    assert_equal(weighted.display_labels[0], "dog & cat")
    _save(weighted, root, "weighted")

    var string_truth = StringTarget(["é", "a", "Ω", "a"], 4, 1)
    var string_prediction = StringTarget(["Ω", "a", "unknown", "Ω"])
    _save(ConfusionMatrixDisplay.from_predictions(string_truth, string_prediction), root, "text")

    var truth_owner = _vector[DType.float32]([3, 99, 0, 99, -0.0])
    var numeric_labels: List[Float32] = [3, 0, 1]
    var truth_column = truth_owner.view_with_layout(Shape(3, 1), NDArrayStrides(-2, 1), offset=4)
    var prediction_column = _vector[DType.float32]([0, 3, 0])
    _save(ConfusionMatrixDisplay[DType.float64].from_predictions(
        truth_column, prediction_column, labels=numeric_labels^, normalize="pred",
    ), root, "strides")
    _save(ConfusionMatrixDisplay.from_predictions(
        _vector[DType.bool]([True, False, True]), _vector[DType.bool]([False, False, True]),
    ), root, "bools")

    var low = Int64.MIN
    var high = Int64.MAX
    var extremes = _vector[DType.int64]([high, 0, low, high - 1])
    var extrema_matrix = extremes.view_with_layout(Shape(2, 2), NDArrayStrides(2, -1), offset=1)
    var direct = ConfusionMatrixDisplay(extrema_matrix)
    assert_false(Bool(direct.figure_))
    extremes[Item(0)] = -10
    direct.plot(colorbar=False)
    _save(direct, root, "direct")
    direct.plot(include_values=False, colorbar=False)
    _save(direct, root, "hidden")
    var saved = direct.figure_.value().to_svg()
    with assert_raises(contains="xticks_rotation"):
        direct.plot(xticks_rotation="diagonal")
    assert_equal(direct.figure_.value().to_svg(), saved)
    with assert_raises(contains=".svg"):
        direct.figure_.value().savefig(root + "/bad.png")

    var features = zeros[DType.float64](Shape(6, 1))
    var values: List[Float64] = [0, 1, 2, 6, 7, 8]
    for i in range(len(values)):
        features[Item(i, 0)] = values[i]
    var eval = zeros[DType.float64](Shape(4, 1))
    var eval_values: List[Float64] = [0, 8, 2, 7]
    for i in range(len(eval_values)):
        eval[Item(i, 0)] = eval_values[i]

    var estimator = GaussianNB[NumericDomain[DType.int64]]()
    var train_labels = _vector[DType.int64]([2, 2, 2, 5, 5, 5])
    var test_labels = _vector[DType.int64]([2, 5, 5, 9])
    with assert_raises(contains="NotFittedError"):
        _ = ConfusionMatrixDisplay.from_estimator(estimator, eval, test_labels)
    _ = estimator.fit(features, train_labels)
    _save(ConfusionMatrixDisplay.from_estimator(estimator, eval, test_labels), root, "estimator")

    var strings = GaussianNB[StringDomain]()
    _ = strings.fit(features, StringTarget(["two", "two", "two", "five", "five", "five"]))
    _save(ConfusionMatrixDisplay.from_estimator(
        strings, eval, StringTarget(["two", "five", "five", "nine"]),
    ), root, "estimator_text")

    var ints = GaussianNB[IntListDomain]()
    _ = ints.fit(features, List[Int]([2, 2, 2, 5, 5, 5]))
    _save(ConfusionMatrixDisplay[DType.float64].from_estimator(
        ints, eval, List[Int]([2, 5, 5, 9]), normalize="all",
    ), root, "estimator_list")

    with assert_raises(contains="inconsistent"):
        _ = ConfusionMatrixDisplay.from_predictions(truth, List[Int]([0]))
    with assert_raises(contains="at least one specified"):
        _ = ConfusionMatrixDisplay.from_predictions(truth, prediction, labels=List[Int]([10]))
    with assert_raises(contains="one name per class"):
        _ = ConfusionMatrixDisplay.from_predictions(truth, prediction, display_labels=List[String](["a"]))
    var weight_column = weights_owner.view_with_layout(Shape(6, 1), NDArrayStrides(1, 1), offset=0)
    with assert_raises(contains="must be a vector"):
        _ = ConfusionMatrixDisplay[DType.float64].from_predictions(
            truth, prediction, sample_weight=weight_column.view(),
        )
    with assert_raises(contains="require ConfusionMatrixDisplay"):
        _ = ConfusionMatrixDisplay.from_predictions(truth, prediction, normalize="true")
    with assert_raises(contains="square"):
        _ = ConfusionMatrixDisplay(zeros[DType.float32](Shape(2, 3)))
    var nonfinite = zeros[DType.float32](Shape(1, 1))
    nonfinite[Item(0, 0)] = nan[DType.float32]()
    var bad = ConfusionMatrixDisplay(nonfinite)
    with assert_raises(contains="must be finite"):
        bad.plot()
