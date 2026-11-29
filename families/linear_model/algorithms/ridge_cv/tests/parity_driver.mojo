from numojo import NDArray, Shape, zeros
from moxie.linear_model import RidgeCV
from moxie.linear_model._ridge import ScalarOrVector, alpha_values
from parity_io import Fixture, ResultLine, fixture_lines, report_error


def as_array(values: ScalarOrVector) raises -> NDArray[DType.float64]:
    var entries = alpha_values(values)
    var a = zeros[DType.float64](Shape(len(entries)))
    for i in range(len(entries)):
        a.unsafe_set(i, entries[i])
    return a^


def run[dtype: DType](case_data: Fixture) raises:
    var alphas = case_data.arrays["alphas"].values.copy()
    var candidate_grid = ScalarOrVector(alphas[0]) if case_data.flag("scalar") else ScalarOrVector(alphas^)
    var mode = case_data.text("mode")
    var model = RidgeCV[dtype](
        candidate_grid^,
        fit_intercept=case_data.flag("intercept"),
        gcv_mode=Optional(mode.copy()) if mode != "none" else None,
        store_cv_results=case_data.flag("store"),
        alpha_per_target=case_data.flag("per_target"),
    )
    var x = case_data.array[dtype]("x")
    var y = case_data.array[dtype]("y")
    if case_data.has("scalar_weight"):
        _ = model.fit(x, y, sample_weight=case_data.number("scalar_weight"))
    elif case_data.has("weights"):
        _ = model.fit(x, y, sample_weight=case_data.array[dtype]("weights"))
    else:
        _ = model.fit(x, y)
    var result = ResultLine(case_data.id)
    result.add("coef", model.coef_)
    result.add("intercept", model.intercept_)
    result.add("predictions", model.predict(x))
    result.add("alpha", as_array(model.alpha_))
    result.add("best_score", as_array(model.best_score_))
    result.integer("scalar_alpha", Int(model.alpha_.isa[Float64]()))
    result.integer("features", model.n_features_in_)
    result.scalar("score", model.score(x, y))
    if model.cv_results_:
        ref errors = model.cv_results_.value()
        result.integer("cv_ndim", errors.ndim)
        for axis in range(errors.ndim):
            result.integer(String("cv_dim", axis), errors.shape[axis])
        result.add("cv_results", errors.reshape(Shape(errors.size)))
    result.emit()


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
