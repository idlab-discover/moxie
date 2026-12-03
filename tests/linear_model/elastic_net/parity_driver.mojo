from numojo import NDArray, zeros, Shape
from moxie.linear_model import CoordinatePathResult, ElasticNet, Lasso
from parity_io import Fixture, ResultLine, fixture_lines, report_error


def random_state(fx: Fixture) raises -> Optional[Int]:
    return Optional(fx.integer("seed")) if fx.has("seed") else None


def fit_elastic_net[dtype: DType](
    mut model: ElasticNet[dtype], fx: Fixture, X: NDArray[dtype], y: NDArray[dtype],
) raises:
    if fx.has("gram"):
        var gram = fx.array[dtype]("gram")
        if fx.has("sw"):
            _ = model.fit(X, y, gram=gram, sample_weight=fx.array[dtype]("sw"))
        else:
            _ = model.fit(X, y, gram=gram)
    elif fx.has("sw"):
        _ = model.fit(X, y, sample_weight=fx.array[dtype]("sw"))
    else:
        _ = model.fit(X, y)


def fit_lasso[dtype: DType](
    mut model: Lasso[dtype], fx: Fixture, X: NDArray[dtype], y: NDArray[dtype],
) raises:
    if fx.has("gram"):
        var gram = fx.array[dtype]("gram")
        if fx.has("sw"):
            _ = model.fit(X, y, gram=gram, sample_weight=fx.array[dtype]("sw"))
        else:
            _ = model.fit(X, y, gram=gram)
    elif fx.has("sw"):
        _ = model.fit(X, y, sample_weight=fx.array[dtype]("sw"))
    else:
        _ = model.fit(X, y)


def run[dtype: DType](fx: Fixture) raises:
    var X = fx.array[dtype]("X")
    var y = fx.array[dtype]("y")
    var model = ElasticNet[dtype]()
    _ = model.set_params(
        alpha=fx.number("alpha"), l1_ratio=fx.number("ratio"),
        fit_intercept=fx.flag("intercept"), tol=fx.number("tol"),
        max_iter=fx.integer("max_iter"), positive=fx.flag("positive"),
        warm_start=fx.flag("warm"), precompute=fx.has("precompute"),
        selection="random" if fx.has("seed") else "cyclic",
        random_state=random_state(fx),
    )
    fit_elastic_net(model, fx, X, y)
    if fx.flag("warm"):
        _ = model.set_params(alpha=model.alpha * 0.5)
        fit_elastic_net(model, fx, X, y)
    var out = ResultLine(fx.id)
    out.add("coef", model.coef_)
    out.add("intercept", model.intercept_)
    out.add("gap", model.dual_gap_)
    out.scalar("score", model.score(X, y))
    var unconverged = 0
    for converged in model.converged_:
        if not converged:
            unconverged += 1
    out.integer("unconverged", unconverged)
    out.add("pred", model.predict(fx.array[dtype]("Z")))
    var iters = zeros[DType.float64](Shape(len(model.n_iter_)))
    for i in range(len(model.n_iter_)):
        iters.unsafe_set(i, Float64(model.n_iter_[i]))
    out.add("iterations", iters)
    out.emit()


def run_lasso[dtype: DType](fx: Fixture) raises:
    var X = fx.array[dtype]("X")
    var y = fx.array[dtype]("y")
    var model = Lasso[dtype]()
    _ = model.set_params(
        alpha=fx.number("alpha"),
        fit_intercept=fx.flag("intercept"), tol=fx.number("tol"),
        max_iter=fx.integer("max_iter"), positive=fx.flag("positive"),
        warm_start=fx.flag("warm"), precompute=fx.has("precompute"),
        selection="random" if fx.has("seed") else "cyclic",
        random_state=random_state(fx),
    )
    fit_lasso(model, fx, X, y)
    if fx.flag("warm"):
        _ = model.set_params(alpha=model.alpha * 0.5)
        fit_lasso(model, fx, X, y)
    var out = ResultLine(fx.id)
    out.add("coef", model.coef_)
    out.add("intercept", model.intercept_)
    out.add("gap", model.dual_gap_)
    out.scalar("score", model.score(X, y))
    var unconverged = 0
    for converged in model.converged_:
        if not converged:
            unconverged += 1
    out.integer("unconverged", unconverged)
    out.add("pred", model.predict(fx.array[dtype]("Z")))
    var iters = zeros[DType.float64](Shape(len(model.n_iter_)))
    for i in range(len(model.n_iter_)):
        iters.unsafe_set(i, Float64(model.n_iter_[i]))
    out.add("iterations", iters)
    out.emit()


def run_path[dtype: DType](fx: Fixture) raises:
    var X = fx.array[dtype]("X")
    var y = fx.array[dtype]("y")
    var initial = Optional[NDArray[dtype]](None)
    if fx.has("initial"):
        initial = fx.array[dtype]("initial")
    var alphas = Optional[NDArray[DType.float64]](None)
    if fx.has("alphas"):
        alphas = fx.array[DType.float64]("alphas")
    var precompute = Optional[Bool](fx.has("precompute"))
    if fx.has("auto"):
        precompute = None
    var gram = Optional[NDArray[dtype]]()
    if fx.has("gram"):
        gram = fx.array[dtype]("gram")
    var cross = Optional[NDArray[dtype]]()
    if fx.has("Xy"):
        cross = fx.array[dtype]("Xy")
    var weights = Optional[NDArray[dtype]]()
    if fx.has("sw"):
        weights = fx.array[dtype]("sw")
    var ratio = fx.number("ratio")
    var count = fx.integer("count")
    var tol = fx.number("tol")
    var max_iter = fx.integer("max_iter")
    var positive = fx.flag("positive")
    var eps = fx.number("eps")
    var selection = "random" if fx.has("seed") else "cyclic"
    var result: CoordinatePathResult[dtype]
    if ratio == 1:
        result = Lasso[dtype].path(
            X, y, eps=eps, n_alphas=count, alphas=alphas, coef_init=initial,
            precompute=precompute, gram=gram, Xy=cross,
            max_iter=max_iter, tol=tol, positive=positive, return_n_iter=True,
            selection=selection, random_state=random_state(fx), sample_weight=weights,
        )
    else:
        result = ElasticNet[dtype].path(
            X, y, l1_ratio=ratio, eps=eps, n_alphas=count, alphas=alphas,
            precompute=precompute, gram=gram, Xy=cross, coef_init=initial,
            max_iter=max_iter, tol=tol, positive=positive,
            return_n_iter=True,
            selection=selection, random_state=random_state(fx), sample_weight=weights,
        )
    var out = ResultLine(fx.id)
    out.add("alphas", result.alphas)
    out.add("coefs", result.coefs)
    out.add("dual_gaps", result.dual_gaps)
    ref counts = result.n_iters.value()
    var iterations = zeros[DType.float64](Shape(len(counts)))
    for i in range(len(counts)):
        iterations.unsafe_set(i, Float64(counts[i]))
    out.add("iterations", iterations)
    out.emit()


def main() raises:
    var lines = fixture_lines()
    for line in lines:
        var fx = Fixture(line)
        try:
            if fx.has("path"):
                if fx.bits == 32:
                    run_path[DType.float32](fx)
                else:
                    run_path[DType.float64](fx)
            elif fx.bits == 32:
                if fx.number("ratio") == 1:
                    run_lasso[DType.float32](fx)
                else:
                    run[DType.float32](fx)
            else:
                if fx.number("ratio") == 1:
                    run_lasso[DType.float64](fx)
                else:
                    run[DType.float64](fx)
        except e:
            report_error(fx.id, e)
