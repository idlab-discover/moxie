from std.memory import bitcast
from std.sys import argv
from std.testing import TestSuite, assert_equal, assert_false, assert_raises, assert_true

from moxie.utils._random import RandomState
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, GradientBoostingStage
from numojo import NDArray, Shape

comptime Values = NDArray[DType.float64]


def _fixture[dtype: DType](rows: Int) raises -> Tuple[ColumnTable[dtype], Values, Values, Values]:
    var signal = NDArray[dtype](Shape(rows, 1))
    var counts = NDArray[DType.int64](Shape(rows))
    var targets = Values(Shape(rows))
    var labels = Values(Shape(rows))
    var weights = Values(Shape(rows))
    for row in range(rows):
        var x = (row * 7) % 23 - 11
        var count = (row * 3) % 17
        signal.unsafe_set(row, Scalar[dtype](x))
        counts.unsafe_set(row, Int64(count))
        targets.unsafe_set(row, Float64(3 * x + count))
        labels.unsafe_set(row, Float64(Int(x + 2 * count >= 16)))
        weights.unsafe_set(row, Float64(1 + row % 5) / 4.0)
    var table = ColumnTable(signal, ["signal"])
    table.add_numeric("count", counts, position=0)
    return (table^, targets^, labels^, weights^)


def _stop(stage: GradientBoostingStage, raw: Values, in_bag: List[Bool]) -> Bool:
    return stage.iteration == 2


def _fail(stage: GradientBoostingStage, raw: Values, in_bag: List[Bool]) raises -> Bool:
    raise Error("monitor failed")


def test_named_regressor_fit_lifecycle() raises:
    var data = _fixture[DType.float32](44)
    ref table = data[0]
    ref y = data[1]
    var model = GradientBoostingRegressor[DType.float32](
        n_estimators=4, warm_start=True, random_state=7,
    )
    with assert_raises(contains="NotFittedError: This GradientBoostingRegressor instance is not fitted yet."):
        _ = model.staged_predict(table)
    _ = model.fit(table, y, sample_weight=data[3])
    var names: List[String] = ["count", "signal"]
    assert_equal(model.feature_names_in_.value(), names)
    assert_false(Bool(clone(model).feature_names_in_))
    var fitted_copy = model.copy()
    var matrix = table._numeric_input()
    var renamed = ColumnTable(matrix, ["signal", "count"])
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.predict(renamed)
    assert_equal(model.predict(table).unsafe_get(0), model.predict(matrix).unsafe_get(0))
    assert_equal(model.apply(renamed).unsafe_get(0), model.apply(matrix).unsafe_get(0))

    _ = model.set_params(n_estimators=5)
    with assert_raises(contains="monitor failed"):
        _ = model.fit(renamed, y, monitor=_fail)
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.n_estimators_, 4)
    _ = model.fit(renamed, y)
    var replacement: List[String] = ["signal", "count"]
    assert_equal(model.feature_names_in_.value(), replacement)
    assert_equal(fitted_copy.feature_names_in_.value(), names)
    _ = model.fit(matrix, y)
    assert_false(Bool(model.feature_names_in_))
    assert_equal(model.predict(table).unsafe_get(0), model.predict(matrix).unsafe_get(0))


def test_named_classifier_validation_and_monitor() raises:
    var data = _fixture[DType.float64](44)
    ref table = data[0]
    ref y = data[2]
    var model = GradientBoostingClassifier(n_estimators=5, random_state=7)
    with assert_raises(contains="NotFittedError: This GradientBoostingClassifier instance is not fitted yet."):
        _ = model.predict_proba(table)
    _ = model.fit(table, y, sample_weight=data[3], monitor=_stop)
    assert_equal(model.n_estimators_, 3)
    var names: List[String] = ["count", "signal"]
    assert_equal(model.feature_names_in_.value(), names)
    assert_false(Bool(clone(model).feature_names_in_))
    var matrix = table._numeric_input()
    var renamed = ColumnTable(matrix, ["other", "signal"])
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.staged_decision_function(renamed)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.score(renamed, y)
    var text = table.copy()
    text.add_strings("text", List[String](length=44, fill="word"))
    with assert_raises(contains="requires numeric storage"):
        _ = model.fit(text, y)
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.n_estimators_, 3)
    assert_true(model.score(table, y) > 0.75)
    _ = model.fit(matrix, y)
    assert_false(Bool(model.feature_names_in_))
    assert_equal(model.score(renamed, y), model.score(matrix, y))


def test_named_fit_with_borrowed_random_state() raises:
    var data = _fixture[DType.float64](44)
    ref table = data[0]
    ref targets = data[1]
    ref labels = data[2]
    ref weights = data[3]
    var rng = RandomState(7)
    var regressor = GradientBoostingRegressor(n_estimators=2, subsample=0.75, warm_start=True)
    _ = regressor.fit(table, targets, sample_weight=weights, random_state=rng)
    var names: List[String] = ["count", "signal"]
    assert_equal(regressor.feature_names_in_.value(), names)
    assert_false(Bool(clone(regressor).feature_names_in_))
    _ = regressor.set_params(n_estimators=3)
    with assert_raises(contains="borrowed random_state"):
        _ = regressor.fit(table, targets)
    var position = rng.state_position()
    with assert_raises(contains="monitor failed"):
        _ = regressor.fit(table, targets, random_state=rng, monitor=_fail)
    assert_true(rng.state_position() != position)
    assert_equal(regressor.n_estimators_, 2)
    assert_equal(regressor.feature_names_in_.value(), names)

    var classifier = GradientBoostingClassifier(n_estimators=5, subsample=0.75)
    _ = classifier.fit(table, labels, random_state=rng)
    assert_equal(classifier.feature_names_in_.value(), names)
    _ = classifier.fit(table, labels, sample_weight=weights, random_state=rng, monitor=_stop)
    assert_equal(classifier.n_estimators_, 3)
    assert_equal(classifier.feature_names_in_.value(), names)


def _emit(values: Values):
    for i in range(values.size):
        print(bitcast[DType.int64](values.unsafe_get(i)))


def _parity() raises:
    var data = _fixture[DType.float64](44)
    ref X = data[0]
    ref targets = data[1]
    ref labels = data[2]
    ref weights = data[3]
    var regressor = GradientBoostingRegressor(n_estimators=5, random_state=7, subsample=0.75)
    var classifier = GradientBoostingClassifier(n_estimators=5, random_state=7, subsample=0.75)
    _ = regressor.fit(X, targets, Optional[Values](weights.copy()), monitor=_stop)
    _ = classifier.fit(X, labels, sample_weight=weights, monitor=_stop)

    for name in regressor.feature_names_in_.value():
        print(name)
    for name in classifier.feature_names_in_.value():
        print(name)
    print(regressor.n_estimators_, classifier.n_estimators_)
    print(bitcast[DType.int64](regressor.score(X, targets, weights.copy())))
    print(bitcast[DType.int64](classifier.score(X, labels, weights.copy())))
    _emit(regressor.predict(X))
    _emit(regressor.apply(X))
    _emit(regressor.oob_scores_)
    for stage in regressor.staged_predict(X):
        _emit(stage)
    _emit(classifier.predict(X))
    _emit(classifier.apply(X))
    _emit(classifier.decision_function(X))
    _emit(classifier.predict_proba(X))
    _emit(classifier.predict_log_proba(X))
    _emit(classifier.oob_scores_)
    for stage in classifier.staged_predict(X):
        _emit(stage)
    for stage in classifier.staged_decision_function(X):
        _emit(stage)
    for stage in classifier.staged_predict_proba(X):
        _emit(stage)


def main() raises:
    if len(argv()) > 1 and argv()[1] == "parity":
        _parity()
    else:
        TestSuite.discover_tests[__functions_in_module()]().run()
