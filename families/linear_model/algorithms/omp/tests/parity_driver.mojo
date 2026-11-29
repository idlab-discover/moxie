from moxie.linear_model import (
    OMPCV,
    OMPGramResult,
    OrthogonalMatchingPursuit,
    OrthogonalMatchingPursuitCV,
    orthogonal_mp,
    orthogonal_mp_gram,
)
from moxie.model_selection import KFold, TimeSeriesSplit
from numojo import NDArray
from parity_io import Fixture, ResultLine, fixture_lines, report_error


def run_cv[dtype: DType](fx: Fixture) raises:
    var X = fx.array[dtype]("design")
    var y = fx.array[dtype]("target")
    var weights = fx.array[dtype]("weights")
    var cv = Optional[OMPCV](None)
    var max_iter = Optional[Int](None)
    if fx.has("max_iter"):
        max_iter = fx.integer("max_iter")
    if fx.has("folds"):
        cv = OMPCV(fx.integer("folds"))
    if fx.has("shuffled"):
        cv = OMPCV(KFold(4, shuffle=True, random_state=17))
    if fx.has("time_series"):
        cv = OMPCV.from_cursor(TimeSeriesSplit(n_splits=4).split(X.shape[0]))
    var model = OrthogonalMatchingPursuitCV[dtype](
        copy=fx.flag("copy"),
        fit_intercept=fx.flag("fit_intercept"),
        cv=cv^,
        max_iter=max_iter,
        n_jobs=fx.integer("n_jobs"),
    )
    _ = model.fit(X, y)
    var result = ResultLine(fx.id)
    result.add("coef", model.coef_)
    result.add("intercept", model.intercept_)
    result.add("prediction", model.predict(X))
    result.scalar("score", model.score(X, y))
    result.scalar("weighted_score", model.score(X, y, weights^))
    result.integer("features", model.n_features_in_)
    result.integer("count", model.n_nonzero_coefs_)
    result.integer("steps", model.n_iter_)
    result.emit()


def run[dtype: DType](fx: Fixture) raises:
    if fx.has("cv_estimator"):
        return run_cv[dtype](fx)
    var count = Optional[Int](None)
    var tol = Optional[Float64](None)
    var norms = Optional[NDArray[dtype]](None)
    if fx.has("count"):
        count = fx.integer("count")
    if fx.has("tol"):
        tol = fx.number("tol")
    if fx.has("norms"):
        norms = fx.array[dtype]("norms")
    var result: OMPGramResult[dtype]
    if fx.has("estimator"):
        var mode = fx.integer("precompute")
        var precompute = Optional[Bool](None)
        if mode >= 0:
            precompute = mode == 1
        var X = fx.array[dtype]("design")
        var y = fx.array[dtype]("target")
        var weights = fx.array[dtype]("weights")
        var model = OrthogonalMatchingPursuit[dtype](
            n_nonzero_coefs=count, tol=tol, precompute=precompute,
            fit_intercept=fx.flag("fit_intercept"),
        )
        _ = model.fit(X, y)
        var output = ResultLine(fx.id)
        output.add("coef", model.coef_)
        output.add("intercept", model.intercept_)
        output.add("prediction", model.predict(X))
        output.scalar("score", model.score(X, y))
        output.scalar("weighted_score", model.score(X, y, weights^))
        output.integer("features", model.n_features_in_)
        output.integer("count", model.n_nonzero_coefs_.or_else(-1))
        for target in range(len(model.n_iter_)):
            var suffix = String(target)
            output.integer("steps" + suffix, model.n_iter_[target])
            output.integer("premature" + suffix, 1 if model.premature_[target] else 0)
        output.emit()
        return
    if fx.has("design"):
        var mode = fx.integer("precompute")
        var precompute = Optional[Bool](None)
        if mode >= 0:
            precompute = mode == 1
        result = orthogonal_mp(
            fx.array[dtype]("design"), fx.array[dtype]("target"),
            n_nonzero_coefs=count, tol=tol, precompute=precompute,
            return_path=fx.flag("path"),
        )
    else:
        result = orthogonal_mp_gram(
            fx.array[dtype]("gram"), fx.array[dtype]("cov"),
            n_nonzero_coefs=count, tol=tol, norms_squared=norms^,
            return_path=fx.flag("path"),
        )
    var output = ResultLine(fx.id)
    output.add("coef", result.coef)
    for target in range(len(result.n_iters)):
        var suffix = String(target)
        output.integer("steps" + suffix, result.n_iters[target])
        output.integer("premature" + suffix, 1 if result.premature[target] else 0)
    for target in range(len(result.paths)):
        ref path = result.paths[target]
        var suffix = String(target)
        output.integer("path_steps" + suffix, path.shape[1])
        if path.shape[1] > 0:
            output.add("path" + suffix, path)
    output.emit()


def main() raises:
    for line in fixture_lines():
        var fx = Fixture(line)
        try:
            if fx.bits == 32:
                run[DType.float32](fx)
            else:
                run[DType.float64](fx)
        except error:
            report_error(fx.id, error)
