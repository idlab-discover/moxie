from std.memory import bitcast
from std.sys import argv
from std.testing import TestSuite, assert_equal, assert_false, assert_raises

from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.ensemble import (
    HistGradientBoostingCategoricalFeatures,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from numojo import NDArray, Shape


comptime _Values = NDArray[DType.float64]


def _fixture(rows: Int, validation: Bool) raises -> Tuple[ColumnTable[DType.float64], _Values, _Values, _Values]:
    var matrix = _Values(Shape(rows, 2 if validation else 1))
    var codes = NDArray[DType.int64](Shape(rows))
    var regression = _Values(Shape(rows))
    var labels = _Values(Shape(rows))
    var weights = _Values(Shape(rows))
    for row in range(rows):
        var x = (row * 7) % 19 - 9
        var code = row % 4 if validation else row % 3
        codes.unsafe_set(row, Int64(code))
        if validation:
            matrix.unsafe_set(2 * row, 100.0)
            matrix.unsafe_set(2 * row + 1, Float64(x))
        else:
            matrix.unsafe_set(row, Float64(x))
        regression.unsafe_set(row, Float64(x + 9 * code))
        labels.unsafe_set(row, Float64((Int(x > 0) + code) % 3 - 1))
        weights.unsafe_set(row, Float64(1 + row % 5) / 4.0)
    var names: List[String] = ["extra", "signal"] if validation else ["signal"]
    var table = ColumnTable(matrix, names)
    table.add_numeric("code", codes, position=0 if validation else 1)
    return (table^, regression^, labels^, weights^)


def test_regression_names_follow_successful_fits() raises:
    var data = _fixture(32, False)
    ref table = data[0]
    ref targets = data[1]
    var model = HistGradientBoostingRegressor(max_iter=3, min_samples_leaf=2, random_state=8)
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(table)
    _ = model.fit(table, targets, sample_weight=data[3].view())
    var names: List[String] = ["signal", "code"]
    assert_equal(model.feature_names_in_.value(), names)
    var clone_model = clone(model)
    assert_false(Bool(clone_model.feature_names_in_))
    var matrix = table._numeric_input()
    var renamed = ColumnTable(matrix, ["code", "signal"])
    with assert_raises(contains="feature names"):
        _ = model.staged_predict(renamed)
    var missing = _Values(Shape(1))
    with assert_raises(contains="ValueError"):
        _ = model.fit(renamed, missing)
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.predict(table).unsafe_get(0), model.predict(matrix).unsafe_get(0))
    _ = model.fit(matrix, targets)
    assert_false(Bool(model.feature_names_in_))


def test_classifier_named_category_validation() raises:
    var data = _fixture(32, False)
    ref table = data[0]
    ref targets = data[2]
    var chosen: List[String] = ["code"]
    var model = HistGradientBoostingClassifier(
        max_iter=3, min_samples_leaf=2, random_state=8, categorical_features=chosen^,
    )
    _ = model.fit(table, targets)
    var names: List[String] = ["signal", "code"]
    var mask: List[Bool] = [False, True]
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.is_categorical_.value(), mask)
    var matrix = table._numeric_input()
    with assert_raises(contains="require named training data"):
        _ = model.fit(matrix, targets)
    var renamed = ColumnTable(matrix, ["signal", "other"])
    with assert_raises(contains="not a column"):
        _ = model.fit(renamed, targets)
    with assert_raises(contains="not a column"):
        _ = model.predict_proba(renamed)
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.score(table, targets), model.score(matrix, targets))
    var params = model.get_params()
    params.categorical_features = String("from_dtype")
    _ = model.set_params(params).fit(matrix, targets)
    assert_false(Bool(model.feature_names_in_))


def _emit(values: _Values):
    for i in range(values.size):
        print(bitcast[DType.int64](values.unsafe_get(i)))


def _parity() raises:
    var train = _fixture(72, False)
    var valid = _fixture(19, True)
    var ordered = ColumnTable(
        valid[0]._select_numeric([2, 0], False), ["signal", "code"],
    )
    for categorical in [False, True]:
        var selection = HistGradientBoostingCategoricalFeatures(String("from_dtype"))
        if categorical:
            var chosen: List[String] = ["code"]
            selection = chosen^
        var validation = valid[0].copy() if categorical else ordered.copy()
        var regressor = HistGradientBoostingRegressor(
            max_iter=5, min_samples_leaf=3, early_stopping=True,
            categorical_features=selection.copy(), random_state=8,
        )
        _ = regressor.fit(
            train[0], train[1], train[3].view(), X_val=validation.copy(),
            y_val=valid[1].view(), sample_weight_val=valid[3].view(),
        )
        var classifier = HistGradientBoostingClassifier(
            max_iter=5, min_samples_leaf=3, early_stopping=True,
            categorical_features=selection^, random_state=8,
        )
        _ = classifier.fit(
            train[0], train[2], train[3].view(), X_val=validation.copy(),
            y_val=valid[2].view(), sample_weight_val=valid[3].view(),
        )
        for name in regressor.feature_names_in_.value():
            print(name)
        for name in classifier.feature_names_in_.value():
            print(name)
        print(regressor.n_iter_, classifier.n_iter_)
        print(bitcast[DType.int64](regressor.score(validation, valid[1], valid[3].view())))
        print(bitcast[DType.int64](classifier.score(validation, valid[2], valid[3].view())))
        _emit(regressor.train_score_)
        _emit(regressor.validation_score_)
        _emit(classifier.train_score_)
        _emit(classifier.validation_score_)
        for stage in regressor.staged_predict(validation):
            _emit(stage)
        for stage in classifier.staged_predict(validation):
            _emit(stage)
        for stage in classifier.staged_predict_proba(validation):
            _emit(stage)
        for stage in classifier.staged_decision_function(validation):
            _emit(stage)
        _emit(regressor.predict(validation))
        _emit(classifier.predict(validation))
        _emit(classifier.predict_proba(validation))
        _emit(classifier.decision_function(validation))


def main() raises:
    if len(argv()) > 1 and argv()[1] == "parity":
        _parity()
    else:
        TestSuite.discover_tests[__functions_in_module()]().run()
