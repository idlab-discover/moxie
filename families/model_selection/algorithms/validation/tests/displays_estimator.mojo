from evaluation import Adapter, Scorer, Dense
from moxie.dummy import DummyRegressor
from moxie.model_selection import (
    LearningCurveDisplay, ValidationCurveDisplay, KFold, GroupKFold,
    StratifiedKFold, IndexSplit, IndexArray,
)
from numojo import Shape, Item, zeros
from std.testing import assert_equal, assert_true, assert_raises


def emit_scores(name: String, train_scores: Dense, test_scores: Dense) raises:
    for row in range(train_scores.shape[0]):
        for fold in range(train_scores.shape[1]):
            print(name, row, fold, train_scores[Item(row, fold)], test_scores[Item(row, fold)])


def check_splitter_displays() raises:
    var X = zeros[DType.float64](Shape(12, 2))
    var y = Dense(Shape(12))
    var weights = Dense(Shape(12))
    var groups = IndexArray(Shape(12))
    var labels = IndexArray(Shape(12))
    for i in range(12):
        y[Item(i)] = Float64((i * 7) % 13)
        weights[Item(i)] = Float64(i + 1)
        groups[Item(i)] = Int64(i % 4)
        labels[Item(i)] = Int64(i % 2)
    var sizes = IndexArray(Shape(2))
    sizes[Item(0)] = 3
    sizes[Item(1)] = 6
    var x = Dense(Shape(2))
    x[Item(0)] = 1
    x[Item(1)] = 2
    var params = List[String](["mean", "median"])
    var estimator = DummyRegressor[]()
    _ = estimator.fit(X, y)
    var prediction = estimator.predict(X)

    var learning = LearningCurveDisplay.from_estimator[Adapter, DType.int64](
        estimator, X, y, Adapter(), cv=GroupKFold(2), groups=groups.copy(),
        fit_metadata=weights.copy(), score_metadata=None, train_sizes=sizes.copy(),
        shuffle=True, random_state=42, score_name=String("Weighted fit"),
        score_type="test", std_display_style=String("errorbar"),
    )
    assert_equal(learning.score_name.value(), "Weighted fit")
    assert_equal(len(learning.errorbar_.value()), 1)
    assert_true(learning.figure_)
    var stratified = LearningCurveDisplay.from_estimator[Adapter, DType.int64](
        estimator, X, y, Adapter(), cv=StratifiedKFold(3), split_target=labels^,
        train_sizes=sizes.copy(),
    )
    for row in range(sizes.size):
        assert_equal(learning.train_sizes[Item(row)], sizes[Item(row)])
        assert_equal(stratified.train_sizes[Item(row)], sizes[Item(row)])
    emit_scores("learning_group", learning.train_scores, learning.test_scores)
    emit_scores("learning_stratified", stratified.train_scores, stratified.test_scores)

    var validation = ValidationCurveDisplay.from_estimator[Adapter](
        estimator, X, y, Adapter(), cv=GroupKFold(3), groups=groups.copy(),
        param_name="strategy", param_range=params, x_values=x,
    )
    assert_true(validation.figure_)
    assert_equal(len(validation.fill_between_.value()), 2)
    var weighted = ValidationCurveDisplay.from_estimator[Adapter](
        estimator, X, y, Adapter(), cv=GroupKFold(3), groups=groups.copy(),
        scoring=Scorer(False), fit_metadata=weights.copy(), score_metadata=None,
        param_name="strategy", param_range=params, x_values=x,
    )
    emit_scores("validation_group", validation.train_scores, validation.test_scores)
    emit_scores("validation_weighted", weighted.train_scores, weighted.test_scores)
    with assert_raises(contains="groups are required"):
        _ = ValidationCurveDisplay.from_estimator[Adapter](
            estimator, X, y, Adapter(), cv=GroupKFold(3),
            param_name="strategy", param_range=params, x_values=x,
        )
    with assert_raises(contains="x_values must match"):
        _ = ValidationCurveDisplay.from_estimator[Adapter](
            estimator, X, y, Adapter(), cv=KFold(3),
            param_name="strategy", param_range=params, x_values=Dense(Shape(1)),
        )
    var after = estimator.predict(X)
    for i in range(y.size):
        assert_equal(prediction[Item(i)], after[Item(i)])


def main() raises:
    var X = zeros[DType.float64](Shape(8, 2))
    var y = Dense(Shape(8))
    for i in range(8):
        y[Item(i)] = Float64(i)
    var cursor = KFold(4).split(8)
    var cv = List[IndexSplit]()
    while True:
        var split = cursor.next()
        if not split:
            break
        cv.append(split.value().copy())
    var sizes = IndexArray(Shape(2))
    sizes[Item(0)] = 2
    sizes[Item(1)] = 6
    var estimator = DummyRegressor[]()
    var learning = LearningCurveDisplay.from_estimator[Adapter, DType.int64](estimator, X, y, Adapter(), Scorer(False), cv, None, None, train_sizes=sizes.copy())
    assert_equal(learning.train_scores.shape[0], 2)
    assert_true(learning.figure_)
    var x = Dense(Shape(2))
    x[Item(0)] = 1
    x[Item(1)] = 2
    var validation = ValidationCurveDisplay.from_estimator[Adapter](estimator, X, y, Adapter(), Scorer(False), cv, None, None, param_name="strategy", param_range=List[String](["mean", "median"]), x_values=x)
    assert_equal(validation.test_scores.shape[1], 4)
    assert_true(validation.figure_)
    assert_true(not estimator.__sklearn_is_fitted__())
    check_splitter_displays()
    print("PASS display factories with real DummyRegressor and original isolation")
