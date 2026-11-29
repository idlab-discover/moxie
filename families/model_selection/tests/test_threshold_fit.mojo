from std.testing import assert_false, assert_raises, assert_true

from moxie._labels import StringTarget
from moxie.metrics._classification import accuracy_score
from moxie.model_selection import FixedThresholdClassifier, IndexSplit
from moxie.model_selection._classification_threshold import _ThresholdSelection
from moxie.naive_bayes import GaussianNB, StringDomain
from moxie.svm import SVC
from numojo import Item, NDArray, Shape, array


comptime Weights = Optional[NDArray[DType.float64]]


def string_accuracy(y: StringTarget, predicted: StringTarget, weights: Weights) raises -> Float64:
    return accuracy_score(y, predicted, sample_weight=weights)


def numeric_accuracy(y: List[Float64], predicted: List[Float64], weights: Weights) raises -> Float64:
    return accuracy_score(
        array[DType.float64](y, [len(y)]),
        array[DType.float64](predicted, [len(predicted)]), sample_weight=weights,
    )


def emit[dtype: DType](name: String, selected: _ThresholdSelection[dtype]) raises:
    for point in range(selected.curve.thresholds.size):
        print(name, selected.curve.thresholds[Item(point)], selected.curve.scores[Item(point)])
    print(name + "_index", selected.best_index)


def probability_cases(folds: List[IndexSplit]) raises:
    var X = array[DType.float64]([-2.9, -1.5, -0.4, 0.3, 0.8, 2.2, -2.1, -0.7, 0.1, 0.9, 1.7, 3.2], [12, 1])
    var y = StringTarget(["ant", "ant", "zebra", "ant", "zebra", "zebra",
                          "ant", "zebra", "ant", "zebra", "ant", "zebra"])
    var fit_weights: List[Float64] = [1, 1, 2, 4, 1, 3, 1, 2, 3, 1, 5, 2]
    var score_weights = array[DType.float64]([2, 1, 3, 1, 4, 1, 4, 1, 3, 1, 2, 5], [12])
    var model = FixedThresholdClassifier(GaussianNB[StringDomain]())

    var automatic = model._fit_tuned_threshold[DType.float64, True](
        X, y, folds, string_accuracy, count=13,
        fit_weights=fit_weights.copy(), score_weights=score_weights.copy(),
    )
    emit("automatic", automatic.selection)
    assert_true(automatic.estimator.__sklearn_is_fitted__())
    assert_false(model.__sklearn_is_fitted__())
    var full_response = automatic.estimator.predict_proba(X)
    for row in range(X.size):
        print("automatic_refit", full_response[Item(row, 1)])

    var single = List[IndexSplit]()
    single.append(folds[0].copy())
    var grid = array[DType.float32]([0.0, 0.27, 0.5, 0.5, 0.72, 1.0], [6])
    var explicit = model._fit_tuned_threshold[DType.float64, True, DType.float32](
        X, y, single, string_accuracy, grid=grid.copy(), refit=False,
        fit_weights=fit_weights.copy(), score_weights=score_weights.copy(),
    )
    grid[Item(0)] = -1
    emit("explicit", explicit.selection)
    var train_response = explicit.estimator.predict_proba(X)
    for row in range(X.size):
        print("explicit_refit", train_response[Item(row, 1)])

    with assert_raises(contains="several folds require refit=True"):
        _ = model._fit_tuned_threshold[DType.float64, True](X, y, folds, string_accuracy, refit=False)
    with assert_raises(contains="one score weight per sample"):
        _ = model._fit_tuned_threshold[DType.float64, True](
            X, y, folds, string_accuracy, score_weights=NDArray[DType.float64](Shape(1)),
        )
    with assert_raises(contains="one fit weight per sample"):
        _ = model._fit_tuned_threshold[DType.float64, True](
            X, y, single, string_accuracy, refit=False, fit_weights=List[Float64](length=1, fill=1.0),
        )
    with assert_raises(contains="y should be a 1d array"):
        var column = StringTarget(y.values(), X.shape[0], 1)
        _ = model._fit_tuned_threshold[DType.float64, True](
            X, column, single, string_accuracy, refit=False,
        )
    with assert_raises(contains="sample index out of bounds"):
        single[0].test[Item(0)] = 12
        _ = model._fit_tuned_threshold[DType.float64, True](X, y, single, string_accuracy)


def decision_case(folds: List[IndexSplit]) raises:
    var x: List[Float64] = [-2.9, -1.5, -0.4, 0.3, 0.8, 2.2, -2.1, -0.7, 0.1, 0.9, 1.7, 3.2]
    var gram = NDArray[DType.float64](Shape(len(x), len(x)))
    for row in range(len(x)):
        for column in range(len(x)):
            gram[Item(row, column)] = x[row] * x[column]
    var y: List[Float64] = [-3, -3, 7, -3, 7, 7, -3, 7, -3, 7, -3, 7]
    var model = FixedThresholdClassifier(SVC(kernel="precomputed"), response_method="decision_function")
    var fitted = model._fit_tuned_threshold[DType.float64, False](
        gram, y, folds, numeric_accuracy, count=11,
    )
    emit("pairwise", fitted.selection)
    var response = fitted.estimator.decision_function(gram)
    for row in range(len(x)):
        print("pairwise_refit", response[Item(row)])


def main() raises:
    var folds = List[IndexSplit]()
    folds.append(IndexSplit(array[DType.int64]([11, 0, 10, 7, 5, 3], [6]),
                            array[DType.int64]([2, 1, 8, 6, 4, 9], [6])))
    folds.append(IndexSplit(folds[0].test.copy(), folds[0].train.copy()))
    probability_cases(folds)
    decision_case(folds)
