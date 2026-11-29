from numojo import NDArray, NDArrayStrides, Shape
from std.utils import Variant

from moxie.linear_model import LinearCV
from moxie.linear_model._coordinate_cv import _CoordinateCV
from moxie.model_selection import KFold
from parity_io import Fixture, ResultLine, fixture_lines, report_error


def values(fx: Fixture, name: String) raises -> List[Float64]:
    var array = fx.array[DType.float64](name)
    var result = List[Float64](capacity=array.size)
    for i in range(array.size):
        result.append(array.unsafe_get(i))
    return result^


def add_table(
    mut out: ResultLine, name: String, data: NDArray[DType.float64],
) raises:
    out.integer(name + "_rank", data.ndim)
    for axis in range(data.ndim):
        out.integer(String(name, "_axis", axis), data.shape[axis])
    var flat = data.view_with_layout(Shape(data.size), NDArrayStrides(1), data.offset)
    out.add(name, flat)


def run[dtype: DType, lasso: Bool, multitask: Bool](fx: Fixture) raises:
    var alphas: Variant[Int, List[Float64]] = fx.integer("count")
    if fx.has("alphas"):
        alphas = values(fx, "alphas")
    var ratios: Variant[Float64, List[Float64]] = 1.0
    if not lasso:
        ratios = values(fx, "ratios")
    var cv = LinearCV(fx.integer("folds"))
    if fx.has("shuffle"):
        cv = LinearCV.from_cursor(
            KFold(fx.integer("folds"), shuffle=True, random_state=42).split(
                fx.array[dtype]("X").shape[0],
            ),
        )
    var precompute = Optional[Bool]()
    if fx.has("gram_mode"):
        precompute = fx.flag("gram_mode")
    var gram = Optional[NDArray[dtype]]()
    if fx.has("gram"):
        gram = fx.array[dtype]("gram")
    var seed = Optional[Int]()
    if fx.has("seed"):
        seed = fx.integer("seed")
    var model = _CoordinateCV[lasso, dtype, multitask](
        l1_ratio=ratios^, alphas=alphas^, cv=cv, eps=fx.number("eps"),
        fit_intercept=fx.flag("intercept"), positive=fx.flag("positive"),
        max_iter=fx.integer("max_iter"), tol=fx.number("tol"),
        n_jobs=fx.integer("jobs"), selection="random" if seed else "cyclic",
        random_state=seed, precompute=precompute, gram=gram^,
    )
    var X = fx.array[dtype]("X")
    var y = fx.array[dtype]("y")
    if fx.has("weights"):
        _ = model.fit(X, y, sample_weight=fx.array[dtype]("weights"))
    elif fx.has("scalar_weight"):
        _ = model.fit(X, y, sample_weight=fx.number("scalar_weight"))
    else:
        _ = model.fit(X, y)
    var out = ResultLine(fx.id)
    add_table(out, "alphas", model.alphas_)
    add_table(out, "mse", model.mse_path_)
    out.scalar("alpha", model.alpha_)
    out.scalar("ratio", model.l1_ratio_)
    out.add("coef", model.coef_)
    out.add("intercept", model.intercept_)
    out.scalar("gap", Float64(model.dual_gap_))
    out.integer("iterations", model.n_iter_)
    out.add("pred", model.predict(X))
    out.scalar("score", model.score(X, y))
    out.emit()


def dispatch[dtype: DType](fx: Fixture) raises:
    if fx.has("multitask"):
        if fx.flag("lasso"):
            run[dtype, True, True](fx)
        else:
            run[dtype, False, True](fx)
    elif fx.flag("lasso"):
        run[dtype, True, False](fx)
    else:
        run[dtype, False, False](fx)


def main() raises:
    for line in fixture_lines():
        var fx = Fixture(line)
        try:
            if fx.bits == 32:
                dispatch[DType.float32](fx)
            else:
                dispatch[DType.float64](fx)
        except error:
            report_error(fx.id, error)
