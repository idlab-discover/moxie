from std.memory import bitcast
from std.sys import argv

from moxie.utils._random import RandomState, check_random_state, seed_global_random_state
from moxie.ensemble import GradientBoostingClassifier, GradientBoostingStage
from moxie.tree import DecisionTreeClassifier
from numojo import NDArray, Shape

from hgb_losses_driver import read_values

comptime Values = NDArray[DType.float64]


def _emit(values: Values):
    for i in range(values.size):
        print(bitcast[DType.int64](values.unsafe_get(i)))


def _emit_rng(rng: RandomState) raises:
    print(rng.state_position(), Int(rng.has_gauss()), bitcast[DType.int64](rng.cached_gauss()))
    for index in range(624):
        print(rng.state_word(index))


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
    var stop = atol(String(fields[10]))
    var custom_init = atol(String(fields[11]))
    var offset = 12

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
        random_state=None if mode & 8 else Optional[Int](seed),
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
    elif custom_init:
        params.init = DecisionTreeClassifier(
            max_depth=1, min_samples_leaf=5,
            random_state=3,
        )
    def monitor(stage: GradientBoostingStage, raw: Values, in_bag: List[Bool]) {imm stop} -> Bool:
        print(
            stage.iteration, bitcast[DType.int64](stage.train_score),
            Int(Bool(stage.oob_score)), bitcast[DType.int64](stage.oob_score.or_else(0.0)),
            Int(Bool(stage.oob_improvement)), bitcast[DType.int64](stage.oob_improvement.or_else(0.0)),
            raw.size, len(in_bag),
        )
        _emit(raw)
        for selected in in_bag:
            print(Int(selected))
        return stage.iteration == stop

    _ = model.set_params(params)
    if mode & 4:
        var rng = RandomState(seed)
        _ = rng.standard_normal()
        if warm:
            _ = model.fit(X, y, weights.copy(), random_state=rng)
            _ = rng.randint(2147483648)
            _ = model.set_params(n_estimators=stages)
        _ = model.fit(X, y, weights.copy(), random_state=rng, monitor=monitor)
        _emit_rng(rng)
    else:
        if mode & 8:
            seed_global_random_state(seed)
            with check_random_state() as rng:
                _ = rng[].standard_normal()
        if stop >= 0 and not warm:
            _ = model.fit(X, y, weights.copy(), monitor=monitor)
        else:
            _ = model.fit(X, y, weights.copy())
        if warm:
            if mode & 8:
                with check_random_state() as rng:
                    _ = rng[].randint(2147483648)
            _ = model.set_params(n_estimators=stages)
            if stop >= 0:
                _ = model.fit(X, y, weights.copy(), monitor=monitor)
            else:
                _ = model.fit(X, y, weights.copy())
        if mode & 8:
            with check_random_state() as rng:
                _emit_rng(rng[])

    print(
        model.n_estimators_,
        model.n_features_in_,
        model.max_features_,
        model.n_trees_per_iteration_,
        model.oob_scores_.size,
    )
    _emit(model.classes_)
    if custom_init:
        _emit(model.initial_estimator_().predict_proba(X.astype[DType.float32]())[0])
    else:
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
