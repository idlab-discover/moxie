from moxie.linear_model import MultiTaskElasticNet, MultiTaskLasso, enet_path
from moxie.linear_model._multitask import _MultiTask
from numojo import NDArray, Shape, zeros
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
    if case_data.has("path"):
        path[dtype](case_data)
        return
    if case_data.flag("lasso"):
        evaluate[dtype, True](case_data)
    else:
        evaluate[dtype, False](case_data)


def path[dtype: DType](case_data: Fixture) raises:
    var alphas = Optional[NDArray[DType.float64]]()
    if case_data.has("alphas"):
        alphas = case_data.array[DType.float64]("alphas")
    var initial = Optional[NDArray[dtype]]()
    if case_data.has("initial"):
        initial = case_data.array[dtype]("initial")
    var gram = Optional[NDArray[dtype]]()
    var cross = Optional[NDArray[dtype]]()
    if case_data.has("gram"):
        gram = case_data.array[dtype]("gram")
        cross = case_data.array[dtype]("cross")
    var weights = Optional[NDArray[dtype]]()
    if case_data.has("sw"):
        weights = case_data.array[dtype]("sw")
    var result = enet_path(
        case_data.array[dtype]("X"), case_data.array[dtype]("y"),
        l1_ratio=case_data.number("ratio"),
        n_alphas=case_data.integer("n_alphas"), alphas=alphas^,
        coef_init=initial^, gram=gram^, Xy=cross^, return_n_iter=True,
        positive=case_data.flag("positive"),
        max_iter=case_data.integer("max_iter"), tol=1e-5,
        early_stopping=case_data.flag("early_stopping"),
        selection="random" if case_data.flag("random") else "cyclic",
        random_state=24, sample_weight=weights^,
    )
    var report = ResultLine(case_data.id)
    report.add("alphas", result.alphas)
    report.add("coefs", result.coefs.reshape(Shape(result.coefs.size)))
    report.integer("tasks", result.coefs.shape[0])
    report.integer("features", result.coefs.shape[1])
    report.integer("candidates", result.coefs.shape[2])
    report.add("gaps", result.dual_gaps)
    ref counts = result.n_iters.value()
    var iterations = zeros[DType.float64](Shape(len(counts)))
    for i in range(len(counts)):
        iterations.unsafe_set(i, Float64(counts[i]))
    report.add("iterations", iterations)
    report.emit()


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
