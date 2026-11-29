from moxie.linear_model import (
    OMPGramResult,
    OrthogonalMatchingPursuit,
    orthogonal_mp,
    orthogonal_mp_gram,
)
from numojo import NDArray
from parity_io import Fixture, ResultLine, fixture_lines, report_error


def run[dtype: DType](fx: Fixture) raises:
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
