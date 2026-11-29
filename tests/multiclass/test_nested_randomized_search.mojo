"""A refitting randomized tree search as a one-vs-rest component."""

from std.testing import assert_equal, assert_false, assert_raises, assert_true

from moxie.base import clone
from moxie.model_selection import (
    DenseSupervisedAdapter, ErrorPolicy, ParameterGrid, RandomizedSearchCV,
)
from moxie.multiclass import OneVsRestClassifier
from moxie.tree import DecisionTreeClassifier
from numojo import Item, NDArray, Shape

comptime Labels = NDArray[DType.int64]
comptime Tree = DecisionTreeClassifier[DType.int64]
comptime TreeRows = DenseSupervisedAdapter[
    Tree, Labels, DType.float32, Int, weight_dtype=DType.float64,
]
comptime Search = RandomizedSearchCV[TreeRows]


def configure_depth(mut tree: Tree, values: Dict[String, Int]) raises:
    var params = tree.get_params()
    params.max_depth = values["max_depth"]
    _ = tree.set_params(params)


def main() raises:
    var X = NDArray[DType.float32](Shape(45, 2))
    var y = Labels(Shape(45))
    for i in range(45):
        var label = i % 3
        X[Item(i, 0)] = Float32(Float64(label) * 1.5 + Float64((i * 7) % 5) / 3)
        X[Item(i, 1)] = Float32(Float64((i * 5) % 11) / 4 - Float64(label))
        y[Item(i)] = Int64(label * 2 - 1)

    var depths = Dict[String, List[Int]]()
    depths["max_depth"] = [1, 2, 3]
    var template = Search(
        Tree(random_state=0), ParameterGrid[Int](depths),
        TreeRows(configure_depth, n_splits=3), n_iter=2, random_state=1,
        error_score=ErrorPolicy(True, 0.0),
    )
    var model = OneVsRestClassifier[Search, DType.float32](template.copy())
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(X)
    var predictions = model.fit(X, y).predict(X)
    var probabilities = model.predict_proba(X)
    assert_false(template.__sklearn_is_fitted__())

    for class_index in range(len(model.estimators_)):
        ref fitted = model.estimators_[class_index].estimator()
        var results = fitted.cv_results_()
        assert_equal(fitted.n_splits_(), 3)
        assert_equal(len(results.params), 2)
        print("class", model.classes_.item(class_index))
        print("best_depth", fitted.best_params_()["max_depth"])
        for candidate in range(len(results.params)):
            print(
                "candidate", results.params[candidate]["max_depth"],
                results.mean_test_score.item(candidate, 0),
                results.rank_test_score.item(candidate, 0),
            )
            for fold in range(fitted.n_splits_()):
                print("fold_score", results.scores.test_scores.item(candidate, fold, 0))

    var copied = model.estimators_[0].estimator().copy()
    var copied_predictions = copied.predict(X)
    var binary_predictions = model.estimators_[0].estimator().predict(X)
    copied.set_params(n_iter=1)
    assert_false(copied.__sklearn_is_fitted__())
    assert_true(model.estimators_[0].estimator().__sklearn_is_fitted__())

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var repeated_predictions = fresh.fit(X, y).predict(X)
    for row in range(y.size):
        assert_equal(copied_predictions.item(row), binary_predictions.item(row))
        assert_equal(repeated_predictions.item(row), predictions.item(row))
        print("prediction", predictions.item(row))
        print(
            "probability", probabilities.item(row, 0),
            probabilities.item(row, 1), probabilities.item(row, 2),
        )
