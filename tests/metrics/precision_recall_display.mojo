"""Exercise binary precision-recall factories and the native figure contract."""

from std.math import nan
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises, assert_true

from moxie.utils.multiclass import StringTarget
from moxie.metrics import PrecisionRecallDisplay
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain
from moxie.svm import SVC
from numojo import Item, NDArrayStrides, Shape, array


def _save(display: PrecisionRecallDisplay, root: String, name: String) raises:
    display.figure_.value().savefig(root + "/" + name + ".svg")


def main() raises:
    var root = String(argv()[1])
    var y = array[DType.int64]([0, 0, 1, 1, 0, 1], [6, 1])
    var scores = array[DType.float32]([0.1, 0.4, 0.35, 0.8, 0.8, 0.5], [6])
    _save(PrecisionRecallDisplay.from_predictions(y, scores), root, "numeric")

    var weights = array[DType.float64]([0.5, 2, 0, 8, 1, 4], [6])
    var reverse = weights.view_with_layout(Shape(6), NDArrayStrides(-1), offset=5)
    var letters = StringTarget(["a&b", "a&b", "é", "é", "a&b", "é"], 6, 1)
    _save(PrecisionRecallDisplay.from_predictions(
        letters, scores, sample_weight=reverse.view(), pos_label="a&b",
        drop_intermediate=False, name="Test <model>", plot_chance_level=True,
        despine=True,
    ), root, "weighted")
    var list_labels: List[String] = ["a&b", "a&b", "é", "é", "a&b", "é"]
    _save(PrecisionRecallDisplay.from_predictions(
        list_labels, scores, pos_label="é",
    ), root, "list")

    var recall = array[DType.float64]([1, 0.5, 0], [3])
    var precision = array[DType.float64]([0.25, 0.75, 1], [3])
    var manual = PrecisionRecallDisplay(precision=precision, recall=recall, name="Initial")
    assert_false(Bool(manual.figure_))
    precision[Item(1)] = 0.99
    with assert_raises(contains="prevalence_pos_label"):
        manual.plot(plot_chance_level=True)
    manual.prevalence_pos_label = nan[DType.float64]()
    with assert_raises(contains="prevalence_pos_label"):
        manual.plot(plot_chance_level=True)
    manual.plot()
    var first = manual.figure_.value().to_svg()
    manual.prevalence_pos_label = 0.25
    manual.plot(name="Replacement", plot_chance_level=True)
    assert_true(first != manual.figure_.value().to_svg())
    assert_equal(manual.name.value(), "Initial")
    _save(manual, root, "manual")

    var pruning_scores = array[DType.float64]([0, 1, 2, 3, 4, 5], [6])
    var pruning_labels: List[Int] = [0, 0, 0, 0, 1, 0]
    var pruned = PrecisionRecallDisplay.from_predictions(
        pruning_labels, pruning_scores, drop_intermediate=True,
    )
    _save(pruned, root, "pruned")
    assert_true(pruned.recall.shape[0] < PrecisionRecallDisplay.from_predictions(
        pruning_labels, pruning_scores,
    ).recall.shape[0])

    var X = array[DType.float64]([0, 1, 2, 3, 4, 5], [6, 1])
    var target = array[DType.int64]([2, 2, 5, 2, 5, 5], [6])
    var nb = GaussianNB[NumericDomain[DType.int64]]()
    with assert_raises(contains="NotFittedError"):
        _ = PrecisionRecallDisplay.from_estimator(nb, X, target)
    _ = nb.fit(X, target)
    _save(PrecisionRecallDisplay.from_estimator(nb, X, target), root, "probability")
    _save(PrecisionRecallDisplay.from_estimator(
        nb, X, target, pos_label=Int64(2), response_method="predict_proba",
    ), root, "probability_low")
    with assert_raises(contains="response method"):
        _ = PrecisionRecallDisplay.from_estimator(nb, X, target, response_method="decision_function")
    with assert_raises(contains="fitted class"):
        _ = PrecisionRecallDisplay.from_estimator(nb, X, target, pos_label=Int64(0))

    var text_model = GaussianNB[StringDomain]()
    var text_target = StringTarget(["low", "low", "upper & high", "low", "upper & high", "upper & high"])
    _ = text_model.fit(X, text_target)
    _save(PrecisionRecallDisplay.from_estimator(
        text_model, X, text_target, pos_label="low",
    ), root, "probability_text")

    var train_labels: List[Int] = [2, 2, 5, 2, 5, 5]
    var svc = SVC[Int](kernel="linear")
    _ = svc.fit(X, train_labels)
    _save(PrecisionRecallDisplay.from_estimator(svc, X, train_labels), root, "decision_auto")
    _save(PrecisionRecallDisplay.from_estimator(
        svc, X, train_labels, response_method="decision_function", pos_label=2,
    ), root, "decision_low")
    with assert_raises(contains="response method"):
        _ = PrecisionRecallDisplay.from_estimator(svc, X, train_labels, response_method="predict_proba")
    with assert_raises(contains="response_method"):
        _ = PrecisionRecallDisplay.from_estimator(svc, X, train_labels, response_method="predict")

    var calibrated = SVC[Int](kernel="linear", probability=True, random_state=23)
    _ = calibrated.fit(X, train_labels)
    var automatic = PrecisionRecallDisplay.from_estimator(calibrated, X, train_labels)
    var explicit = PrecisionRecallDisplay.from_estimator(
        calibrated, X, train_labels, response_method="predict_proba",
    )
    assert_equal(automatic.figure_.value().to_svg(), explicit.figure_.value().to_svg())

    _save(PrecisionRecallDisplay.from_predictions(
        List[Int]([0, 0]), array[DType.float64]([0.1, 0.4], [2]),
        plot_chance_level=True,
    ), root, "single_class")

    var multi: List[Int] = [0, 0, 1, 1, 2, 2]
    with assert_raises(contains="binary"):
        _ = PrecisionRecallDisplay.from_predictions(multi, scores, pos_label=2)
    with assert_raises(contains="pos_label"):
        _ = PrecisionRecallDisplay.from_predictions(list_labels, scores)
    with assert_raises(contains="pos_label"):
        _ = PrecisionRecallDisplay.from_predictions(y, scores, pos_label=Int64(2))
    with assert_raises(contains="nonzero"):
        _ = PrecisionRecallDisplay.from_predictions(
            y, scores, sample_weight=array[DType.float64]([0, 0, 0, 0, 0, 0], [6]),
        )
    with assert_raises(contains="at least one"):
        _ = PrecisionRecallDisplay.from_predictions(
            List[Int](), array[DType.float64]([], [0]),
        )
    with assert_raises(contains="inconsistent"):
        _ = PrecisionRecallDisplay.from_predictions(y, precision)
    manual.precision = array[DType.float64]([0, 1], [2])
    with assert_raises(contains="same nonzero"):
        manual.plot()
    assert_true(Bool(manual.figure_))
    with assert_raises(contains=".svg"):
        manual.figure_.value().savefig(root + "/no.png")
    with assert_raises(contains="finite"):
        scores[Item(2)] = nan[DType.float32]()
        _ = PrecisionRecallDisplay.from_predictions(y, scores)
