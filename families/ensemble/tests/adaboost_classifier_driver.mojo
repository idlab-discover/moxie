from std.memory import bitcast
from std.sys import argv
from std.testing import assert_raises

from numojo import NDArray, Shape
from moxie.compose import ColumnTable
from moxie.ensemble import AdaBoostClassifier
from moxie.tree import DecisionTreeClassifier

from hgb_losses_driver import read_values

comptime Values = NDArray[DType.float64]


def emit(values: Values):
    for i in range(values.size):
        print(bitcast[DType.int64](values.unsafe_get(i)))


def main() raises:
    var source = open(String(argv()[1]), "r").read()
    var fields = source.strip().split(" ")
    var rows = atol(String(fields[0]))
    var columns = atol(String(fields[1]))
    var limit = atol(String(fields[2]))
    var seed = atol(String(fields[3]))
    var depth = atol(String(fields[4]))
    var rate = bitcast[DType.float64](Int64(atol(String(fields[5]))))
    var weighted = atol(String(fields[6])) != 0
    var offset = 7
    var X = Values(Shape(rows, columns))
    var y = Values(Shape(rows))
    var weight = Values(Shape(rows))
    read_values(fields, offset, X)
    read_values(fields, offset, y)
    read_values(fields, offset, weight)
    var names = List[String](capacity=columns)
    for column in range(columns):
        names.append(String(t"feature_{column}"))
    var table = ColumnTable(X, names)
    var model = AdaBoostClassifier(
        n_estimators=limit, learning_rate=rate, random_state=seed
    )
    if depth > 0:
        var tree = DecisionTreeClassifier[feature_dtype=DType.float64](
            max_depth=depth, random_state=3
        )
        _ = model.set_params(estimator=tree^)
    if weighted:
        _ = model.fit(table, y, sample_weight=weight)
    else:
        _ = model.fit(table, y)
    if model.n_classes_ == 1:
        names[0] = "renamed"
        var renamed = ColumnTable(X, names)
        with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
            _ = model.predict_proba(renamed)
    print(
        len(model),
        model.n_features_in_,
        model.n_classes_,
        len(model.fit_warnings_),
    )
    if not model.feature_names_in_:
        raise Error("named fit did not record feature names")
    for name in model.feature_names_in_.value():
        print(name)
    for member in model.estimators_:
        print(member.get_params().random_state.or_else(-1))
    emit(model.classes_())
    emit(model.estimator_weights_)
    emit(model.estimator_errors_)
    emit(model.feature_importances_())
    emit(model.predict(table))
    emit(model.decision_function(table))
    emit(model.predict_proba(table))
    emit(model.predict_log_proba(table))
    print(bitcast[DType.int64](model.score(table, y, sample_weight=weight.copy())))
    if model.n_classes_ > 1:
        for values in model.staged_predict(table):
            emit(values)
        for values in model.staged_decision_function(table):
            emit(values)
        for values in model.staged_predict_proba(table):
            emit(values)
        for score in model.staged_score(table, y, sample_weight=weight.copy()):
            print(bitcast[DType.int64](score))
