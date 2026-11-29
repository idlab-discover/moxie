"""Exercise checked metric collections directly and in weighted CV."""

from std.testing import assert_equal, assert_false, assert_raises

from moxie.linear_model import LogisticRegression
from moxie.metrics import (
    ClassificationScorer,
    check_scoring,
    fbeta_score,
    make_scorer,
)
from moxie.model_selection import (
    DenseSupervisedAdapter,
    ErrorPolicy,
    KFold,
    cross_validate,
)
from numojo import Item, NDArray, array

comptime Model = LogisticRegression[]
comptime Dense = NDArray[DType.float64]
comptime Labels = NDArray[DType.int64]
comptime Weights = Optional[Dense]
comptime Scorer = ClassificationScorer[Model]
comptime Adapter = DenseSupervisedAdapter[Model, Labels, S=Scorer]


def f2(y: Labels, predicted: Labels, weights: Weights) raises -> Float64:
    return fbeta_score(y, predicted, beta=2, sample_weight=weights)


def f_half(y: Labels, predicted: Labels, weights: Weights) raises -> Float64:
    return fbeta_score(y, predicted, beta=0.5, sample_weight=weights)


def fail(y: Labels, predicted: Labels, weights: Weights) raises -> Float64:
    raise Error("custom metric failure")


def main() raises:
    var model = Model()
    var X = array[DType.float64](
        [0, 1, 7, 8, 2, 3, 6, 9, 0.5, 2.5, 7.5, 9.5], [12, 1]
    )
    var y = array[DType.int64]([0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1], [12])
    var weights = array[DType.float64](
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [12]
    )

    var names: List[String] = ["f1_macro", "accuracy"]
    var checked = check_scoring(model, scoring=names)
    names[0] = "recall_macro"
    assert_equal(checked.metric_names()[0], "f1_macro")
    assert_equal(checked.metric_names()[1], "accuracy")
    with assert_raises(contains="NotFittedError"):
        _ = checked.score(model, X, y, None)

    var result = cross_validate[Adapter](
        model,
        X,
        y,
        Adapter(),
        scorers=checked.scorers(),
        metric_names=checked.metric_names(),
        cv=KFold(3),
        fit_metadata=None,
        score_metadata=weights.view(),
        error_score=ErrorPolicy(True, 0),
    )
    assert_false(model.__sklearn_is_fitted__())
    for column in range(2):
        print(
            "cv_" + result.scores.metric_names[column],
            result.scores.test_scores[Item(0, 0, column)],
            result.scores.test_scores[Item(0, 1, column)],
            result.scores.test_scores[Item(0, 2, column)],
        )

    var empty = List[String]()
    with assert_raises(contains="nonempty"):
        _ = check_scoring(model, scoring=empty)
    with assert_raises(contains="duplicate metric name"):
        _ = check_scoring(model, scoring=["accuracy", "accuracy"])
    with assert_raises(contains="unknown scorer"):
        _ = check_scoring(model, scoring=["accuracy", "missing"])

    var aliases = Dict[String, String]()
    with assert_raises(contains="nonempty"):
        _ = check_scoring(model, scoring=aliases)
    aliases[""] = "accuracy"
    with assert_raises(contains="metric names must be nonempty"):
        _ = check_scoring(model, scoring=aliases)
    aliases = {"second": "accuracy", "first": "f1_macro"}
    var named = check_scoring(model, scoring=aliases)
    assert_equal(named.metric_names()[0], "second")
    assert_equal(named.metric_names()[1], "first")

    var custom = {
        "f2": make_scorer[Model](f2),
        "f_half": make_scorer[Model](f_half),
    }
    var checked_custom = check_scoring(model, scoring=custom)
    custom["f2"] = make_scorer[Model](fail)
    var failing = check_scoring(model, scoring=custom)

    _ = model.fit(X, y)
    var direct = checked.score(model, X, y, weights.view())
    var aliased = named.score(model, X, y, weights.view())
    assert_equal(direct["accuracy"], aliased["second"])
    assert_equal(direct["f1_macro"], aliased["first"])
    print("direct_named", direct["f1_macro"], direct["accuracy"])
    var custom_scores = checked_custom.score(model, X, y, weights.view())
    print("direct_custom", custom_scores["f2"], custom_scores["f_half"])
    with assert_raises(contains="custom metric failure"):
        _ = failing.score(model, X, y, weights.view())
