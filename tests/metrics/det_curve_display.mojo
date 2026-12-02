"""Exercise dense binary DET factories and the SVG figure contract."""

from std.math import nan
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises, assert_true

from moxie.utils.multiclass import StringTarget
from moxie.metrics import DetCurveDisplay
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain
from moxie.svm import SVC
from numojo import Item, NDArray, NDArrayStrides, Shape, array


def _save(display: DetCurveDisplay, root: String, name: String) raises:
    display.figure_.value().savefig(root + "/" + name + ".svg")


def main() raises:
    var root = String(argv()[1])
    var y = array[DType.int64]([0, 0, 0, 1, 1, 0, 1, 1, 0], [9, 1])
    var scores = array[DType.float32]([0.94, 0.85, 0.75, 0.97, 0.70, 0.80, 0.20, 0.10, 0.30], [9])
    var pruned = DetCurveDisplay.from_predictions(y, scores)
    var full = DetCurveDisplay.from_predictions(y, scores, drop_intermediate=False)
    assert_true(pruned.fpr.shape[0] < full.fpr.shape[0])
    _save(pruned, root, "pruned")
    _save(full, root, "full")

    var weights = array[DType.float64]([0.5, 2, 0, 8, 1, 4, 0.25, 3, 5], [9])
    var reversed = weights.view_with_layout(Shape(9), NDArrayStrides(-1), offset=8)
    var labels: List[String] = ["a&b", "a&b", "a&b", "é", "é", "a&b", "é", "é", "a&b"]
    var letters = StringTarget(labels.copy(), 9, 1)
    _save(DetCurveDisplay.from_predictions(
        letters, scores, sample_weight=reversed.view(), pos_label="a&b",
        drop_intermediate=False, name="Test <model>",
    ), root, "weighted")
    _save(DetCurveDisplay.from_predictions(labels, scores, pos_label="é"), root, "list")

    var fpr = array[DType.float64]([1.1, 0.9, 0.4, 0.01, -0.1], [5])
    var reverse_fpr = fpr.view_with_layout(Shape(5), NDArrayStrides(-1), offset=4)
    var fnr = array[DType.float64]([1, 0.8, nan[DType.float64](), 0.05, 0], [5, 1])
    var manual = DetCurveDisplay(fpr=reverse_fpr, fnr=fnr, name="Initial", pos_label="yes")
    assert_false(Bool(manual.figure_))
    fpr[Item(1)] = 0.99
    manual.plot()
    var before = manual.figure_.value().to_svg()
    manual.plot(name="Replacement")
    assert_true(before != manual.figure_.value().to_svg())
    assert_equal(manual.name.value(), "Initial")
    assert_equal(manual.fpr[Item(0)], 2.220446049250313e-16)
    assert_equal(manual.fpr[Item(4)], 1 - 2.220446049250313e-16)
    assert_equal(manual.fnr[Item(0, 0)], 1 - 2.220446049250313e-16)
    assert_equal(manual.fpr[Item(3)], 0.9)
    assert_equal(fnr[Item(0, 0)], 1)
    assert_equal(fpr[Item(4)], -0.1)
    _save(manual, root, "manual")

    var lower = NDArray[DType.float64](Shape(20))
    var upper = NDArray[DType.float64](Shape(20))
    var rate: Float64 = 3e-16
    for row in range(20):
        lower[Item(row)] = rate
        upper[Item(row)] = 1 - rate
        rate *= 4
    var tails = DetCurveDisplay(fpr=lower, fnr=upper)
    tails.plot(name="Tails")
    _save(tails, root, "tails")

    var X = array[DType.float64]([0, 1, 2, 3, 4, 5], [6, 1])
    var target = array[DType.int64]([2, 2, 5, 2, 5, 5], [6])
    var nb = GaussianNB[NumericDomain[DType.int64]]()
    with assert_raises(contains="NotFittedError"):
        _ = DetCurveDisplay.from_estimator(nb, X, target)
    _ = nb.fit(X, target)
    _save(DetCurveDisplay.from_estimator(nb, X, target), root, "probability")
    with assert_raises(contains="response method"):
        _ = DetCurveDisplay.from_estimator(nb, X, target, response_method="decision_function")
    with assert_raises(contains="fitted class"):
        _ = DetCurveDisplay.from_estimator(nb, X, target, pos_label=Int64(0))

    var text_model = GaussianNB[StringDomain]()
    var text_target = StringTarget(["low", "low", "upper & high", "low", "upper & high", "upper & high"])
    _ = text_model.fit(X, text_target)
    _save(DetCurveDisplay.from_estimator(
        text_model, X, text_target, pos_label="low", response_method="predict_proba",
    ), root, "probability_text")

    var train_labels: List[Int] = [2, 2, 5, 2, 5, 5]
    var svc = SVC[Int](kernel="linear")
    _ = svc.fit(X, train_labels)
    _save(DetCurveDisplay.from_estimator(svc, X, train_labels), root, "decision_auto")
    _save(DetCurveDisplay.from_estimator(
        svc, X, train_labels, response_method="decision_function", pos_label=2,
    ), root, "decision_low")
    with assert_raises(contains="response method"):
        _ = DetCurveDisplay.from_estimator(svc, X, train_labels, response_method="predict_proba")

    with assert_raises(contains="two classes"):
        _ = DetCurveDisplay.from_predictions(List[Int]([1, 1]), array[DType.float64]([0.1, 0.4], [2]))
    with assert_raises(contains="binary"):
        _ = DetCurveDisplay.from_predictions(List[Int]([0, 0, 0, 1, 1, 0, 2, 2, 0]), scores, pos_label=2)
    with assert_raises(contains="pos_label"):
        _ = DetCurveDisplay.from_predictions(labels, scores)
    with assert_raises(contains="inconsistent"):
        _ = DetCurveDisplay.from_predictions(y, fnr)
    with assert_raises(contains="finite"):
        scores[Item(2)] = nan[DType.float32]()
        _ = DetCurveDisplay.from_predictions(y, scores)
    with assert_raises(contains="same number"):
        manual.fnr = array[DType.float64]([0, 1], [2])
        manual.plot()
    with assert_raises(contains=".svg"):
        manual.figure_.value().savefig(root + "/invalid.png")
