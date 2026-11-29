from std.sys import argv
from std.testing import assert_equal, assert_raises, assert_true
from numojo import NDArray, NDArrayStrides, Shape, full, zeros

from moxie.base import clone
from moxie.linear_model import ClassWeight, LinearCV, LogisticRegressionCV, LogisticRegressionCVParams
from moxie.model_selection._indices import IndexSplit
from parity_io import Fixture, ResultLine, fixture_lines, report_error


def contract[dtype: DType](solver: String) raises:
    var data = zeros[dtype](Shape(15, 4))
    var y = zeros[DType.int32](Shape(15, 1))
    for i in range(15):
        y.unsafe_set(i, Int32(i % 3 * 7 - 3))
        data.unsafe_set(i * 4, Scalar[dtype](i % 3))
        data.unsafe_set(i * 4 + 2, Scalar[dtype](i) / 15)
    var X = data.view_with_layout(Shape(15, 2), NDArrayStrides(4, 2), 0)
    var model = LogisticRegressionCV[dtype, DType.int32](
        Cs=[0.02, 1.0, 2.0], cv=3, solver=solver.copy(),
    )
    with assert_raises():
        _ = model.predict(X)
    var prediction = model.fit(X, y, sample_weight=2.0).predict(X)
    assert_equal(prediction.ndim, 1)
    assert_equal(model.classes_.unsafe_get(0), Int32(-3))
    assert_equal(model.classes_.unsafe_get(2), Int32(11))
    assert_equal(model.get_n_features_in(), 2)
    assert_equal(model.coefs_paths_.shape, Shape(3, 1, 3, 3, 3))
    assert_equal(model.n_iter_.shape, Shape(3, 1, 3))
    assert_equal(model.scores_.shape, Shape(3, 1, 3))
    assert_equal(model.predict_log_proba(X).shape, Shape(15, 3))
    var unfitted = clone(model)
    assert_true(not unfitted.__sklearn_is_fitted__())
    var opts = unfitted.get_params()
    assert_equal(opts.solver, solver)
    opts.n_jobs = 2
    _ = unfitted.set_params(opts)
    var weights = full[dtype](Shape(30), 2)
    var weight_view = weights.view_with_layout(Shape(15), NDArrayStrides(2), 1)
    _ = unfitted.fit(X, y, sample_weight=weight_view)
    assert_equal(unfitted.C_, model.C_)
    for i in range(model.coefs_paths_.size):
        assert_equal(unfitted.coefs_paths_.unsafe_get(i), model.coefs_paths_.unsafe_get(i))
    for i in range(model.scores_.size):
        assert_equal(unfitted.scores_.unsafe_get(i), model.scores_.unsafe_get(i))
    var single_class = zeros[DType.int32](Shape(15))
    with assert_raises():
        _ = model.fit(X, single_class)
    assert_equal(model.predict(X).unsafe_get(2), prediction.unsafe_get(2))
    var unsupported = model.get_params()
    unsupported.solver = "unsupported"
    _ = model.set_params(unsupported)
    with assert_raises():
        _ = model.fit(X, y)
    assert_equal(model.predict(X).unsafe_get(2), prediction.unsafe_get(2))
    opts.Cs = 1
    opts.fit_intercept = False
    _ = model.set_params(opts).fit(X, y)
    assert_equal(model.C_, Float64(Scalar[dtype](0.0001)))
    assert_equal(model.coefs_paths_.shape, Shape(3, 1, 1, 3, 2))
    assert_equal(model.intercept_.unsafe_get(0), Scalar[dtype](0))
    assert_equal(data.unsafe_get(2 * 4 + 2), Scalar[dtype](2) / 15)


def run[dtype: DType](fx: Fixture) raises:
    var Cs = LogisticRegressionCVParams.CGrid(fx.integer("count"))
    if fx.has("Cs"):
        var grid = fx.array[DType.float64]("Cs")
        var values = List[Float64](capacity=grid.size)
        for i in range(grid.size):
            values.append(grid.unsafe_get(i))
        Cs = values^
    var class_weight = Optional[ClassWeight](None)
    if fx.text("class_weight") == "balanced":
        class_weight = ClassWeight.balanced_weights()
    elif fx.text("class_weight") == "explicit":
        var weights: Dict[Int, Float64] = {-3: 1.7}
        class_weight = ClassWeight.explicit(weights^)
    var model = LogisticRegressionCV[dtype]()
    var params = model.get_params()
    params.Cs = Cs^
    if fx.has("folds"):
        params.cv = fx.integer("folds")
    if fx.has("train_a"):
        var splits = List[IndexSplit]()
        var suffixes = ["_a", "_b"]
        for suffix in suffixes:
            splits.append(IndexSplit(
                fx.array[DType.int64]("train" + suffix), fx.array[DType.int64]("test" + suffix),
            ))
        params.cv = LinearCV(splits)
    params.class_weight = class_weight^
    params.fit_intercept = fx.flag("intercept")
    params.refit = fx.flag("refit")
    params.tol = fx.number("tol")
    params.max_iter = fx.integer("max_iter")
    if fx.has("solver"):
        params.solver = fx.text("solver")
    _ = model.set_params(params)
    var X = fx.array[dtype]("X")
    var y = fx.array[DType.int64]("y")
    var sw = Optional[NDArray[dtype]](None)
    if fx.has("sw"):
        sw = fx.array[dtype]("sw")
        _ = model.fit(X, y, sample_weight=sw.value())
    else:
        _ = model.fit(X, y)
    var Z = fx.array[dtype]("Z")
    var result = ResultLine(fx.id)
    result.add("Cs", model.Cs_)
    result.scalar("C", model.C_)
    result.add("classes", model.classes_)
    result.add("coef", model.coef_)
    result.add("intercept", model.intercept_)
    result.add("path", model.coefs_paths_.reshape(Shape(model.coefs_paths_.size)))
    result.add("scores", model.scores_.reshape(Shape(model.scores_.size)))
    result.add("iterations", model.n_iter_.reshape(Shape(model.n_iter_.size)))
    result.add("decision", model.decision_function(Z))
    result.add("predictions", model.predict(Z))
    result.add("probability", model.predict_proba(Z))
    result.scalar("score", model.score(X, y, sample_weight=sw))
    result.emit()


def main() raises:
    if len(argv()) == 1:
        for solver in ["lbfgs", "newton-cg", "newton-cholesky"]:
            contract[DType.float32](solver)
            contract[DType.float64](solver)
        print("PASS: LogisticRegressionCV Float32 and Float64 contracts")
        return
    for line in fixture_lines():
        var fx = Fixture(line)
        try:
            if fx.bits == 32:
                run[DType.float32](fx)
            else:
                run[DType.float64](fx)
        except error:
            report_error(fx.id, error)
