from moxie.linear_model import MultiTaskElasticNet, MultiTaskLasso
from moxie.linear_model._multitask import _MultiTask
from parity_io import Fixture, ResultLine, fixture_lines, report_error


def evaluate[dtype: DType, lasso: Bool](case_data: Fixture) raises:
    var selection = "random" if case_data.flag("random") else "cyclic"
    comptime if lasso:
        var model = MultiTaskLasso[dtype](
            case_data.number("alpha"), fit_intercept=case_data.flag("intercept"),
            max_iter=case_data.integer("max_iter"), tol=case_data.number("tol"),
            selection=selection.copy(), random_state=case_data.integer("seed"),
            warm_start=case_data.has("refit"),
        )
        fit_and_report(model, case_data)
    else:
        var model = MultiTaskElasticNet[dtype](
            case_data.number("alpha"), l1_ratio=case_data.number("ratio"),
            fit_intercept=case_data.flag("intercept"), max_iter=case_data.integer("max_iter"),
            tol=case_data.number("tol"), selection=selection.copy(),
            random_state=case_data.integer("seed"), warm_start=case_data.has("refit"),
        )
        fit_and_report(model, case_data)


def fit_and_report[lasso: Bool, dtype: DType](mut model: _MultiTask[lasso, dtype], case_data: Fixture) raises:
    var X = case_data.array[dtype]("X")
    var y = case_data.array[dtype]("y")
    if case_data.has("weights"):
        _ = model.fit(X, y, sample_weight=case_data.array[dtype]("weights"))
    elif case_data.has("scalar_weight"):
        _ = model.fit(X, y, sample_weight=case_data.number("scalar_weight"))
    else:
        _ = model.fit(X, y)
    if case_data.has("refit"):
        _ = model.set_params(alpha=case_data.number("refit")).fit(X, y)
    var result = ResultLine(case_data.id)
    result.add("coef", model.coef_)
    result.add("intercept", model.intercept_)
    result.add("pred", model.predict(X))
    result.scalar("gap", model.dual_gap_)
    result.scalar("eps", model.eps_)
    result.scalar("score", model.score(X, y))
    result.integer("n_iter", model.n_iter_)
    result.integer("converged", Int(model.converged_))
    result.emit()


def run[dtype: DType](case_data: Fixture) raises:
    if case_data.flag("lasso"):
        evaluate[dtype, True](case_data)
    else:
        evaluate[dtype, False](case_data)


def main() raises:
    for line in fixture_lines():
        var case_data = Fixture(line)
        try:
            if case_data.bits == 32:
                run[DType.float32](case_data)
            else:
                run[DType.float64](case_data)
        except error:
            report_error(case_data.id, error)
