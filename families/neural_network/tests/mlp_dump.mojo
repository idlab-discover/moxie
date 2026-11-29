"""Public estimator fixtures for mlp_parity.py."""

from numojo import NDArray, NDArrayStrides, Shape, ones, zeros
from std.math import inf, isnan
from std.testing import assert_raises
from moxie.neural_network import MLPClassifier, MLPRegressor
from moxie.warnings import FitWarning


def emit[dtype: DType](values: NDArray[dtype]) raises:
    print(values.ndim)
    for axis in range(values.ndim):
        print(values.shape[axis])
    for i in range(values.size):
        print(Float64(values.unsafe_get(i)))


def emit_model[dtype: DType](
    counts: Tuple[Int, Int, Int, Int, Int], activation: String,
    loss: Float64, best_loss: Optional[Float64], weighted_score: Float64,
    var loss_curve: Optional[List[Float64]], coefs: List[NDArray[dtype]],
    intercepts: List[NDArray[dtype]], warnings: List[FitWarning],
) raises:
    print(counts[0], counts[1], counts[2], counts[3], counts[4], activation)
    print(loss, best_loss.or_else(0), weighted_score)
    var curve = (loss_curve^).or_else(List[Float64]())
    print(len(curve))
    for value in curve:
        print(value)
    for coef in coefs:
        emit(coef)
    for bias in intercepts:
        emit(bias)
    print(len(warnings))
    for warning in warnings:
        print(warning.category)
        # JSON-style escaping keeps multiline L-BFGS diagnostics on one line.
        print(warning.message.replace("\n", "\\n"))


def emit_validation(scores: Optional[List[Float64]], best: Optional[Float64]) raises:
    ref curve = scores.value()
    print(len(curve), best.value())
    for value in curve:
        print(value)


def indicators(rows: Int, step: Int = 0) raises -> NDArray[DType.int64]:
    var y = zeros[DType.int64](Shape(rows, 3))
    for row in range(rows):
        for column in range(3):
            y.unsafe_set(row * 3 + column, Int64(((row + step) >> column) & 1))
    return y^


def run_cases[dtype: DType](warm_start: Bool, early_stopping: Bool = False) raises:
    var X = zeros[dtype](Shape(8, 2))
    var weights = zeros[dtype](Shape(8))
    for row in range(8):
        X.unsafe_set(row * 2, Scalar[dtype](row - 3) / 4)
        X.unsafe_set(row * 2 + 1, Scalar[dtype](row * row % 7 - 3) / 4)
        weights.unsafe_set(row, Scalar[dtype](row % 3 + 1) / 2)

    comptime solvers = ("lbfgs", "sgd", "adam")
    comptime for i in range(3):
        comptime solver = solvers[i]
        comptime parameter_dtype = DType.float64 if solver == "lbfgs" else dtype
        if early_stopping and solver == "lbfgs":
            continue
        for weighted_case in range(2):
            var weighted = weighted_case == 1
            # A count of zero selects the three-column multilabel fixture.
            for classes in range(4):
                var y: NDArray[DType.int64]
                if classes == 0:
                    y = indicators(8)
                else:
                    y = zeros[DType.int64](Shape(8, 1))
                    for row in range(8):
                        y.unsafe_set(row, Int64(3 * (row % classes) - 4))
                var clf = MLPClassifier[dtype](
                    [4, 3], "tanh", solver=solver, alpha=0.03,
                    batch_size=3, max_iter=12 if early_stopping else 6, random_state=42,
                    tol=0.01 if early_stopping else 0.0, warm_start=warm_start,
                    early_stopping=early_stopping, validation_fraction=0.375,
                    n_iter_no_change=2 if early_stopping else 10,
                    learning_rate="adaptive" if early_stopping and weighted else "constant",
                )
                for step in range(3 if warm_start else 1):
                    if step == 1:
                        _ = clf.set_params(alpha=0.06, learning_rate_init=0.02)
                    if weighted:
                        _ = clf.fit(X, y, sample_weight=weights)
                    else:
                        _ = clf.fit(X, y)
                    print(clf.parameter_dtype() == DType.float64)
                    emit_model(
                        (clf.n_iter_(), clf.t_(), clf.n_outputs_(), clf.n_layers_(),
                         clf.get_n_features_in()), clf.out_activation_(), clf.loss_(),
                        clf.best_loss_(), clf.score(X, y, Optional(weights.copy())),
                        clf.loss_curve_(), clf.coefs_[parameter_dtype](),
                        clf.intercepts_[parameter_dtype](), clf.fit_warnings,
                    )
                    emit(clf.classes_())
                    emit(clf.predict(X))
                    emit(clf.predict_proba(X))
                    emit(clf.predict_log_proba(X))
                    if early_stopping:
                        emit_validation(clf.validation_scores_(), clf.best_validation_score_())
                    comptime if solver == "lbfgs" and dtype == DType.float32:
                        emit(clf.predict_proba[DType.float64](X))
                        emit(clf.predict_log_proba[DType.float64](X))

            for kind in range(3):
                var width = 2 if kind == 1 else 1
                var y = zeros[dtype](Shape(8, width) if width > 1 else Shape(8))
                for row in range(8):
                    var difference = X.unsafe_get(row * 2) - X.unsafe_get(row * 2 + 1)
                    for column in range(width):
                        y.unsafe_set(row * width + column, 1 + difference / Scalar[dtype](column + 1))
                var reg = MLPRegressor[dtype](
                    "poisson" if kind == 2 else "squared_error",
                    [4, 3], "tanh", solver=solver, alpha=0.03,
                    batch_size=3, max_iter=12 if early_stopping else 6, random_state=42,
                    tol=0.01 if early_stopping else 0.0, warm_start=warm_start,
                    early_stopping=early_stopping, validation_fraction=0.375,
                    n_iter_no_change=2 if early_stopping else 10,
                    learning_rate="adaptive" if early_stopping and weighted else "constant",
                )
                for step in range(3 if warm_start else 1):
                    if step == 1:
                        _ = reg.set_params(alpha=0.06, learning_rate_init=0.02)
                    if weighted:
                        _ = reg.fit(X, y, sample_weight=weights)
                    else:
                        _ = reg.fit(X, y)
                    print(reg.parameter_dtype() == DType.float64)
                    emit_model(
                        (reg.n_iter_(), reg.t_(), reg.n_outputs_(), reg.n_layers_(),
                         reg.get_n_features_in()), reg.out_activation_(), reg.loss_(),
                        reg.best_loss_(), reg.score(X, y, Optional(weights.copy())),
                        reg.loss_curve_(), reg.coefs_[parameter_dtype](),
                        reg.intercepts_[parameter_dtype](), reg.fit_warnings,
                    )
                    emit(reg.predict(X))
                    if early_stopping:
                        emit_validation(reg.validation_scores_(), reg.best_validation_score_())
                    comptime if solver == "lbfgs" and dtype == DType.float32:
                        emit(reg.predict[DType.float64](X))


def dump_poisson_overflow[dtype: DType]() raises:
    var X = zeros[dtype](Shape(6, 1))
    var y = ones[dtype](Shape(6))
    var model = MLPRegressor[dtype](
        "poisson", [], solver="sgd", alpha=0, max_iter=1, random_state=1,
    )
    _ = model.fit(X, y)
    for rows in [1, 2]:
        var extreme = zeros[dtype](Shape(rows, 1))
        extreme.unsafe_set(0, -10000)
        print(model.predict(extreme).unsafe_get(0) == inf[dtype]())
        with assert_raises(contains="expected finite predictions for R2 scoring"):
            _ = model.score(extreme, ones[dtype](Shape(rows)))

    # Seed 1 puts rows 4 and 2 in the validation set after initialization.
    X.unsafe_set(4, -10000)
    X.unsafe_set(2, -10000)
    _ = model.set_params(early_stopping=True, validation_fraction=1.0 / 3).fit(X, y)
    print(isnan(model.validation_scores_().value()[0]))
    print(model.best_validation_score_().value() == -inf[DType.float64]())


def dump_weighted_lbfgs_warm_start() raises:
    var X = zeros[DType.float32](Shape(4, 1))
    var y = zeros[DType.float32](Shape(4))
    y.unsafe_set(1, 1)
    y.unsafe_set(3, 2)
    var storage = zeros[DType.float32](Shape(4))
    storage.unsafe_set(0, 4)
    storage.unsafe_set(1, -16777216)
    storage.unsafe_set(2, 1)
    storage.unsafe_set(3, 16777216)
    var weights = storage.view_with_layout(Shape(4), NDArrayStrides(-1), 3)
    var model = MLPRegressor[DType.float32](
        hidden_layer_sizes=[], solver="lbfgs", alpha=0.25,
        max_iter=1, random_state=42, warm_start=True, tol=0,
    )
    _ = model.fit(X, y)
    _ = model.set_params(tol=1.4).fit(X, y, sample_weight=weights)
    print(model.loss_(), model.n_iter_())
    print(model.coefs_[DType.float64]()[0].unsafe_get(0))
    print(model.intercepts_[DType.float64]()[0].unsafe_get(0))


def dump_float32_probabilities() raises:
    var X = zeros[DType.float32](Shape(6, 1))
    var query = zeros[DType.float32](Shape(6, 1))
    var probes: List[Float32] = [-4000, -420, 0, 60, 420, 4000]
    for row in range(query.size):
        query.unsafe_set(row, probes[row])

    for solver in ["lbfgs", "sgd", "adam"]:
        for classes in [2, 0, 3]:
            var y = indicators(X.shape[0]) if classes == 0 else zeros[DType.int64](Shape(X.shape[0]))
            if classes:
                for row in range(y.size):
                    y.unsafe_set(row, Int64(row % classes))
            var model = MLPClassifier[DType.float32](
                [], solver=solver, alpha=0, max_iter=1, random_state=42, tol=1,
                learning_rate_init=1e-30,
            )
            _ = model.fit(X, y)
            print(model.n_iter_())
            emit(model.predict_proba(query))
            emit(model.predict_proba[DType.float64](query))
            emit(model.predict_log_proba(query))
            emit(model.predict_log_proba[DType.float64](query))


def main() raises:
    for warm_start in [False, True]:
        run_cases[DType.float32](warm_start)
        run_cases[DType.float64](warm_start)
    run_cases[DType.float32](False, early_stopping=True)
    run_cases[DType.float64](False, early_stopping=True)
    dump_poisson_overflow[DType.float32]()
    dump_poisson_overflow[DType.float64]()
    dump_weighted_lbfgs_warm_start()
    dump_float32_probabilities()
