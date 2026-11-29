from std.memory import bitcast
from std.sys import argv

from moxie.ensemble import GradientBoostingClassifier
from numojo import NDArray, Shape

from hgb_losses_driver import read_values

comptime Values = NDArray[DType.float64]


def _emit(values: Values):
    for i in range(values.size):
        print(bitcast[DType.int64](values.unsafe_get(i)))


def _run_case[origin: ImmOrigin](fields: List[StringSpan[origin]]) raises:
    var loss = String(fields[0])
    var n = atol(String(fields[1]))
    var p = atol(String(fields[2]))
    var stages = atol(String(fields[3]))
    var seed = atol(String(fields[4]))
    var mode = atol(String(fields[5]))
    var weighted = atol(String(fields[6])) != 0
    var warm = atol(String(fields[7]))
    var features = atol(String(fields[8]))
    var zero = atol(String(fields[9])) != 0
    var offset = 10

    var X = Values(Shape(n, p))
    var y = Values(Shape(n))
    read_values(fields, offset, X)
    read_values(fields, offset, y)
    var weights = Optional[Values]()
    if weighted:
        var w = Values(Shape(n))
        read_values(fields, offset, w)
        weights = w^

    var model = GradientBoostingClassifier(
        loss=loss^,
        n_estimators=warm if warm > 0 else stages,
        learning_rate=0.25,
        max_depth=2,
        random_state=seed,
        subsample=0.65 if mode & 1 else 1.0,
        n_iter_no_change=Optional[Int](3) if mode & 2 else None,
        validation_fraction=0.25,
        tol=0.5,
        warm_start=warm > 0,
    )
    var params = model.get_params()
    if features:
        params.max_features = String("sqrt")
        params.max_leaf_nodes = 3
        params.min_samples_leaf = Float64(0.1)
    if zero:
        params.init = String("zero")
    _ = model.set_params(params).fit(X, y, weights.copy())
    if warm:
        params.n_estimators = stages
        _ = model.set_params(params).fit(X, y, weights.copy())

    print(
        model.n_estimators_,
        model.n_features_in_,
        model.max_features_,
        model.n_trees_per_iteration_,
        model.oob_scores_.size,
    )
    _emit(model.classes_)
    _emit(model.init_())
    print(bitcast[DType.int64](model.score(X, y, weights.copy())))
    print(bitcast[DType.int64](model.oob_score_.or_else(0.0)))
    _emit(model.train_score_)
    _emit(model.oob_scores_)
    _emit(model.oob_improvement_)
    _emit(model.feature_importances_())
    _emit(model.predict(X))
    _emit(model.decision_function(X))
    _emit(model.predict_proba(X))
    _emit(model.predict_log_proba(X))
    _emit(model.apply(X))
    for prediction in model.staged_predict(X):
        _emit(prediction)
    for decision in model.staged_decision_function(X):
        _emit(decision)
    for probabilities in model.staged_predict_proba(X):
        _emit(probabilities)


def main() raises:
    for line in open(argv()[1], "r").read().split("\n"):
        if line.byte_length() != 0:
            _run_case(line.split(" "))
