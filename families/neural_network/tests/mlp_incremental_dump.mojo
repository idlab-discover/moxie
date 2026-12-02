"""Public fit/partial_fit sequences for mlp_incremental_parity.py."""

from numojo import NDArray, NDArrayStrides, Shape, zeros
from std.testing import assert_raises
from moxie.utils._random import RandomState
from moxie.base import clone
from moxie.multioutput import MultiOutputClassifier
from moxie.neural_network import MLPClassifier, MLPRegressor
from mlp_dump import emit, emit_model, indicators


def data[dtype: DType](step: Int) raises -> Tuple[NDArray[dtype], NDArray[dtype]]:
    var rows = 2 if step == 2 else 6
    var X = zeros[dtype](Shape(rows, 2))
    var weights = zeros[dtype](Shape(rows))
    for row in range(rows):
        X.unsafe_set(row * 2, Scalar[dtype](row + step - 3) / 4)
        X.unsafe_set(row * 2 + 1, Scalar[dtype]((row * row + step) % 7 - 3) / 4)
        weights.unsafe_set(row, Scalar[dtype](row % 3 + 1) / 2)
    return (X^, weights^)


def classifier[dtype: DType](solver: String, explicit: Bool, count: Int) raises:
    var rng = RandomState(42)
    var clf = MLPClassifier[dtype](
        [4, 3], "tanh", solver=solver, alpha=0.03,
        batch_size=3, max_iter=2, random_state=None if explicit else Optional(42),
        learning_rate="adaptive" if explicit else "invscaling", learning_rate_init=0.03,
        tol=10.0, n_iter_no_change=1,
    )
    var domain = zeros[DType.int64](Shape(3 if count == 0 else count))
    for index in range(domain.size):
        domain.unsafe_set(index, Int64(2 - index if count == 0 else 3 * (count - index - 1) - 4))
    for step in range(5):
        var batch = data[dtype](step)
        ref X = batch[0]
        ref weights = batch[1]
        var y: NDArray[DType.int64]
        if count == 0:
            y = indicators(X.shape[0], step)
        else:
            y = zeros[DType.int64](Shape(X.shape[0]))
            for row in range(y.size):
                # The first seeded batch omits the final declared class.
                var present = count - 1 if step == 0 and not explicit else count
                y.unsafe_set(row, Int64(3 * ((row + step) % present) - 4))
        if explicit:
            if step == 0:
                _ = clf.fit(X, y, rng, sample_weight=weights)
            else:
                _ = clf.partial_fit(X, y, rng, sample_weight=weights)
        elif step == 0:
            _ = clf.partial_fit(X, y, classes=domain.copy())
        else:
            _ = clf.partial_fit(X, y)

        print(clf.parameter_dtype() == DType.float64)
        emit_model(
            (clf.n_iter_(), clf.t_(), clf.n_outputs_(), clf.n_layers_(), clf.get_n_features_in()),
            clf.out_activation_(), clf.loss_(), clf.best_loss_(),
            clf.score(X, y, Optional(weights.copy())), clf.loss_curve_(), clf.coefs_(),
            clf.intercepts_(), clf.fit_warnings,
        )
        emit(clf.classes_())
        emit(clf.predict(X))
        emit(clf.predict_proba(X))
        emit(clf.predict_log_proba(X))
        if explicit:
            var probe = rng.copy()
            print(probe.next_uint32())


def regressor[dtype: DType](solver: String, explicit: Bool, poisson: Bool) raises:
    var rng = RandomState(42)
    var reg = MLPRegressor[dtype](
        "poisson" if poisson else "squared_error", [4, 3], "tanh",
        solver=solver, alpha=0.03, batch_size=3, max_iter=2,
        random_state=None if explicit else Optional(42),
        learning_rate="adaptive" if explicit else "invscaling", learning_rate_init=0.03,
        tol=10.0, n_iter_no_change=1,
    )
    for step in range(5):
        var batch = data[dtype](step)
        ref X = batch[0]
        ref weights = batch[1]
        var y = zeros[dtype](Shape(X.shape[0]) if poisson else Shape(X.shape[0], 2))
        for row in range(X.shape[0]):
            var diff = X.unsafe_get(row * 2) - X.unsafe_get(row * 2 + 1)
            if poisson:
                y.unsafe_set(row, 2 + diff)
            else:
                y.unsafe_set(row * 2, 2 + diff)
                y.unsafe_set(row * 2 + 1, 2 + diff / 2)
        if explicit:
            if step == 0:
                _ = reg.partial_fit(X, y, rng)
            else:
                _ = reg.partial_fit(X, y, rng, sample_weight=weights)
        elif step == 0:
            _ = reg.fit(X, y, sample_weight=weights)
        else:
            _ = reg.partial_fit(X, y, sample_weight=weights)

        print(reg.parameter_dtype() == DType.float64)
        emit_model(
            (reg.n_iter_(), reg.t_(), reg.n_outputs_(), reg.n_layers_(), reg.get_n_features_in()),
            reg.out_activation_(), reg.loss_(), reg.best_loss_(),
            reg.score(X, y, Optional(weights.copy())), reg.loss_curve_(), reg.coefs_(),
            reg.intercepts_(), reg.fit_warnings,
        )
        emit(reg.predict(X))
        if explicit:
            var probe = rng.copy()
            print(probe.next_uint32())


def cases[dtype: DType]() raises:
    for solver in ["sgd", "adam"]:
        for explicit in [False, True]:
            for count in [0, 2, 3]:
                classifier[dtype](solver, explicit, count)
            for poisson in [False, True]:
                regressor[dtype](solver, explicit, poisson)


def routed_classifier[dtype: DType, label_dtype: DType = DType.int64]() raises:
    var child = MLPClassifier[dtype, label_dtype]([3], solver="sgd", batch_size=3, random_state=42)
    _ = child.set_partial_fit_request(classes="batch_classes", sample_weight="batch_weights")
    var model = MultiOutputClassifier[MLPClassifier[dtype, label_dtype], dtype, label_dtype](clone(child))
    var classes = List[NDArray[label_dtype]]()
    for count in [2, 3]:
        var domain = zeros[label_dtype](Shape(count))
        for index in range(count):
            domain.unsafe_set(index, Scalar[label_dtype](3 * (count - index - 1) - 4))
        classes.append(domain^)
    var class_metadata = {"batch_classes": classes^}
    for step in range(2):
        var batch = data[dtype](step)
        ref X = batch[0]
        ref weights = batch[1]
        var y = zeros[label_dtype](Shape(X.shape[0], 2))
        for row in range(X.shape[0]):
            for column in range(2):
                var present = column + 1 + step
                y.unsafe_set(2 * row + column, Scalar[label_dtype](3 * ((row + step) % present) - 4))
        var metadata = {"batch_weights": weights.astype[DType.float64]()}
        if step == 0:
            _ = model.partial_fit(X, y, classes_metadata=class_metadata, metadata=metadata)
        else:
            _ = model.partial_fit(X, y, metadata=metadata)
        for column in range(2):
            ref fitted = model.estimators_[column]
            var target = zeros[label_dtype](Shape(X.shape[0]))
            for row in range(X.shape[0]):
                target.unsafe_set(row, y.unsafe_get(2 * row + column))
            print(fitted.parameter_dtype() == DType.float64)
            emit_model(
                (fitted.n_iter_(), fitted.t_(), fitted.n_outputs_(), fitted.n_layers_(), fitted.get_n_features_in()),
                fitted.out_activation_(), fitted.loss_(), fitted.best_loss_(),
                fitted.score(X, target, Optional(weights.copy())), fitted.loss_curve_(),
                fitted.coefs_(), fitted.intercepts_(), fitted.fit_warnings,
            )
            emit(model.classes_[column])
            emit(fitted.predict(X))
            emit(fitted.predict_proba(X))
            emit(fitted.predict_log_proba(X))


def boolean_classifier[dtype: DType, solver: StaticString]() raises:
    comptime Label = NDArray[DType.bool]
    comptime Estimator = MLPClassifier[dtype, DType.bool]
    comptime parameter_dtype = DType.float64 if solver == "lbfgs" else dtype
    var model = Estimator([3], solver=solver, batch_size=3, max_iter=2, random_state=42)
    var domain = zeros[DType.bool](Shape(2))
    domain.unsafe_set(0, True)
    for step in range(5 if solver != "lbfgs" else 3):
        var batch = data[dtype](step)
        ref X = batch[0]
        ref weights = batch[1]
        var rows = X.shape[0]
        var labels = zeros[DType.bool](Shape(rows))
        for row in range(rows):
            labels.unsafe_set(rows - 1 - row, step in (0, 3) or row % 2 == 0)
        var y: Label
        if step == 2:
            y = zeros[DType.bool](Shape(rows, 2))
            for row in range(rows):
                y.unsafe_set(2 * row, row == 0)
                y.unsafe_set(2 * row + 1, row == 1)
        else:
            y = labels.view_with_layout(Shape(rows), NDArrayStrides(-1), rows - 1)
        if step < 3:
            _ = model.fit(X, y, sample_weight=weights)
        elif step == 3:
            model = clone(model)
            with assert_raises(contains="classes must be provided"):
                _ = model.partial_fit(X, y)
            _ = model.partial_fit(X, y, classes=domain.copy(), sample_weight=weights)
        else:
            _ = model.partial_fit(X, y, sample_weight=weights)
        if step == 2:
            var too_wide = zeros[DType.bool](Shape(rows, 3))
            with assert_raises(contains="multilabel column indices must fit"):
                _ = model.fit(X, too_wide)

        print(model.parameter_dtype() == DType.float64)
        emit_model(
            (model.n_iter_(), model.t_(), model.n_outputs_(), model.n_layers_(),
             model.get_n_features_in()), model.out_activation_(), model.loss_(),
            model.best_loss_(), model.score(X, y, weights.copy()), model.loss_curve_(),
            model.coefs_[parameter_dtype](), model.intercepts_[parameter_dtype](),
            model.fit_warnings,
        )
        var classes: Label = model.classes_()
        var prediction: Label = model.predict(X)
        emit(classes)
        emit(prediction)
        emit(model.predict_proba(X))
        emit(model.predict_log_proba(X))
        comptime if solver == "lbfgs" and dtype == DType.float32:
            emit(model.predict_proba[DType.float64](X))
            emit(model.predict_log_proba[DType.float64](X))


def floating_classifier[dtype: DType, label_dtype: DType, solver: StaticString]() raises:
    comptime Label = NDArray[label_dtype]
    comptime Estimator = MLPClassifier[dtype, label_dtype]
    comptime parameter_dtype = DType.float64 if solver == "lbfgs" else dtype
    var model = Estimator([3], solver=solver, batch_size=3, max_iter=2, random_state=42)
    var domain = zeros[label_dtype](Shape(3))
    domain.unsafe_set(0, 16777216)
    domain.unsafe_set(1, -7)
    domain.unsafe_set(2, Scalar[label_dtype](16777217 if label_dtype == DType.float64 else 2))
    for step in range(5 if solver != "lbfgs" else 3):
        var batch = data[dtype](step)
        ref X = batch[0]
        ref weights = batch[1]
        var rows = X.shape[0]
        var y: Label
        if step == 2:
            y = zeros[label_dtype](Shape(rows, 3))
            for row in range(rows):
                y.unsafe_set(3 * row + row, 1)
        else:
            var labels = zeros[label_dtype](Shape(rows))
            var active_classes = 2 if step == 3 else 3
            for row in range(rows):
                labels.unsafe_set(rows - 1 - row, domain.unsafe_get((row + step) % active_classes))
            # Exercise both strided column labels and vectors.
            if step == 0:
                y = labels.view_with_layout(Shape(rows, 1), NDArrayStrides(-1, 1), rows - 1)
            else:
                y = labels.view_with_layout(Shape(rows), NDArrayStrides(-1), rows - 1)
        if step < 3:
            _ = model.set_params(warm_start=step == 1).fit(X, y, sample_weight=weights)
        elif step == 3:
            model = clone(model)
            _ = model.partial_fit(X, y, classes=domain.copy(), sample_weight=weights)
        else:
            _ = model.partial_fit(X, y, sample_weight=weights)

        print(model.parameter_dtype() == DType.float64)
        emit_model(
            (model.n_iter_(), model.t_(), model.n_outputs_(), model.n_layers_(),
             model.get_n_features_in()), model.out_activation_(), model.loss_(),
            model.best_loss_(), model.score(X, y, weights.copy()), model.loss_curve_(),
            model.coefs_[parameter_dtype](), model.intercepts_[parameter_dtype](),
            model.fit_warnings,
        )
        var classes: Label = model.classes_()
        var prediction: Label = model.predict(X)
        emit(classes)
        emit(prediction)
        emit(model.predict_proba(X))
        emit(model.predict_log_proba(X))
        comptime if solver == "lbfgs" and dtype == DType.float32:
            emit(model.predict_proba[DType.float64](X))
            emit(model.predict_log_proba[DType.float64](X))


def main() raises:
    cases[DType.float32]()
    cases[DType.float64]()
    routed_classifier[DType.float32]()
    routed_classifier[DType.float64]()
    routed_classifier[DType.float32, DType.float64]()
    routed_classifier[DType.float64, DType.float32]()
    comptime solvers = ("lbfgs", "sgd", "adam")
    comptime for index in range(len(solvers)):
        boolean_classifier[DType.float32, solvers[index]]()
        boolean_classifier[DType.float64, solvers[index]]()
    comptime for index in range(len(solvers)):
        floating_classifier[DType.float32, DType.float64, solvers[index]]()
        floating_classifier[DType.float64, DType.float32, solvers[index]]()
