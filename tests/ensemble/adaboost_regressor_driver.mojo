from std.memory import bitcast
from std.sys import argv

from numojo import NDArray, Shape
from moxie.utils._random import RandomState
from moxie.ensemble import AdaBoostRegressor
from moxie.tree import DecisionTreeRegressor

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
    var normal_draws = atol(String(fields[7]))
    var loss = String(fields[8])
    var offset = 9
    var X = Values(Shape(rows, columns))
    var y = Values(Shape(rows))
    var weight = Values(Shape(rows))
    read_values(fields, offset, X)
    read_values(fields, offset, y)
    read_values(fields, offset, weight)
    var model = AdaBoostRegressor(
        n_estimators=limit,
        learning_rate=rate,
        loss=loss,
        random_state=seed,
    )
    if depth > 0:
        var tree = DecisionTreeRegressor[DType.float64](
            max_depth=depth, random_state=3
        )
        _ = model.set_params(estimator=tree^)
    var fit_weight = Optional[Values]()
    if weighted:
        fit_weight = weight.copy()
    var rng = RandomState(seed)
    if normal_draws > 0:
        for _ in range(normal_draws):
            _ = rng.standard_normal()
        _ = model.fit_with_random_state(X, y, rng, fit_weight)
        print(rng.randint(2147483647))
    else:
        _ = model.fit(X, y, fit_weight)
    print(len(model), model.n_features_in_, len(model.fit_warnings_))
    for member in model.estimators_:
        print(member.get_params().random_state.or_else(-1))
    emit(model.estimator_weights_)
    emit(model.estimator_errors_)
    emit(model.feature_importances_())
    emit(model.predict(X))
    print(bitcast[DType.int64](model.score(X, y, sample_weight=weight.copy())))
    for values in model.staged_predict(X):
        emit(values)
    for score in model.staged_score(X, y, sample_weight=weight.copy()):
        print(bitcast[DType.int64](score))
