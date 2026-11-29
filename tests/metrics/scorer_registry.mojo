"""Exercise the public scorer registry and its dense cross-validation composition."""
from named_classification_scoring import FixedPrediction

from std.testing import assert_false, assert_raises

from moxie.linear_model import LogisticRegression
from moxie.metrics import ClassificationScorer, get_scorer, get_scorer_names
from moxie.model_selection import (
    DenseSupervisedAdapter,
    ErrorPolicy,
    IndexSplit,
    KFold,
    cross_validate,
)
from numojo import Item, NDArray, Shape, Strides, array

comptime Estimator = LogisticRegression[]
comptime Labels = NDArray[DType.int64]
comptime Scorer = ClassificationScorer[Estimator]
comptime Adapter = DenseSupervisedAdapter[Estimator, Labels, S=Scorer]


def check_predictions() raises:
    comptime Binary = FixedPrediction[List[Int]]
    var binary = Binary(List[Int]([0, 1, 1, 0]))
    var truth: List[Int] = [0, 0, 1, 1]
    var backing = array[DType.float32]([4.0, 3.0, 2.0, 1.0], [4])
    var weights = backing.view_with_layout(Shape(4), Strides(-1), 3)
    var matrix = array[DType.int64]([1, 0, 1, 0, 0, 1, 1, 1], [4, 2])
    comptime Multilabel = FixedPrediction[Labels]
    var multilabel = Multilabel(array[DType.int64]([1, 0, 1, 1, 0, 1, 0, 1], [4, 2]))
    for name in get_scorer_names():
        print("name_" + name)
        var binary_scorer = get_scorer[Binary, DType.float32](name)
        var multilabel_scorer = get_scorer[Multilabel](name)
        if name.endswith("_samples"):
            with assert_raises(contains="samples averaging requires multilabel targets"):
                _ = binary_scorer.score(binary, 0, truth, None)
            print("multilabel_" + name, multilabel_scorer.score(multilabel, 0, matrix, None))
        else:
            print("binary_" + name, binary_scorer.score(binary, 0, truth, weights.view()))

    comptime Text = FixedPrediction[List[String]]
    var text = Text(List[String](["cat", "dog", "dog", "cat"]))
    var text_truth: List[String] = ["cat", "cat", "dog", "dog"]
    var macro = get_scorer[Text]("f1_macro")
    print("string_f1_macro", macro.score(text, 0, text_truth, None))
    var matthews = get_scorer[Text]("matthews_corrcoef")
    print("string_matthews_corrcoef", matthews.score(text, 0, text_truth, None))
    with assert_raises(contains="pos_label"):
        _ = get_scorer[Text]("f1").score(text, 0, text_truth, None)
    with assert_raises(contains="binary or multiclass targets"):
        _ = get_scorer[Multilabel]("matthews_corrcoef").score(multilabel, 0, matrix, None)

    print("default_accuracy", ClassificationScorer[Binary]().score(binary, 0, truth, None))
    for invalid in ["", "unknown", "Accuracy", "f1_binary", "precision_macro_extra"]:
        with assert_raises(contains="unknown scorer"):
            _ = get_scorer[Binary](invalid)
    with assert_raises(contains="NotFittedError"):
        _ = get_scorer[Binary]("accuracy").score(Binary(None), 0, truth, None)


def check_cv() raises:
    var X = array[DType.float64]([0, 1, 7, 8, 2, 3, 6, 9, 0.5, 2.5, 7.5, 9.5], [12, 1])
    var y = array[DType.int64]([0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1], [12])
    var weights = array[DType.float64]([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [12])
    var names: List[String] = [
        "accuracy", "balanced_accuracy", "f1_weighted", "jaccard_weighted",
        "matthews_corrcoef",
    ]
    var scorers = List[Scorer]()
    for name in names:
        scorers.append(get_scorer[Estimator](name))
    var estimator = Estimator()
    var adapter = Adapter(scoring=scorers[0].copy())
    var folds = List[IndexSplit]()
    var cursor = KFold(3).split(y.shape[0])
    while True:
        var fold = cursor.next()
        if not fold:
            break
        folds.append(fold.take())
    var result = cross_validate[Adapter](
        estimator, X, y, adapter, scorers, names, folds, None, weights^,
        error_score=ErrorPolicy(True, 0.0),
    )
    assert_false(estimator.__sklearn_is_fitted__())
    for metric in range(len(names)):
        ref scores = result.scores.test_scores
        print("cv_" + names[metric], scores[Item(0, 0, metric)],
              scores[Item(0, 1, metric)], scores[Item(0, 2, metric)])


def main() raises:
    check_predictions()
    check_cv()
