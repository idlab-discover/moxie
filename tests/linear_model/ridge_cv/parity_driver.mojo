from numojo import NDArray, Shape, zeros
from moxie.linear_model import ClassWeight, LinearCV, RidgeCV, RidgeClassifierCV
from moxie.linear_model._ridge import ScalarOrVector, alpha_values
from moxie.model_selection._split import KFold, TimeSeriesSplit
from callable_scorer import ClassifierValidationScorer, ValidationScorer
from parity_io import Fixture, ResultLine, fixture_lines, report_error


def as_array(values: ScalarOrVector) raises -> NDArray[DType.float64]:
    var entries = alpha_values(values)
    var a = zeros[DType.float64](Shape(len(entries)))
    for i in range(len(entries)):
        a.unsafe_set(i, entries[i])
    return a^


def read_cv(case_data: Fixture, n_samples: Int) raises -> Optional[LinearCV]:
    var cv = Optional[LinearCV](None)
    if case_data.has("folds"):
        var folds = case_data.text("folds")
        if folds == "shuffled":
            cv = LinearCV(KFold(4, shuffle=True, random_state=41))
        elif folds == "time_series":
            cv = LinearCV.from_cursor(TimeSeriesSplit(n_splits=3).split(n_samples))
        else:
            cv = LinearCV(case_data.integer("folds"))
    return cv^


def run[dtype: DType](case_data: Fixture) raises:
    var alphas = case_data.arrays["alphas"].values.copy()
    var candidate_grid = ScalarOrVector(alphas[0]) if case_data.flag("scalar") else ScalarOrVector(alphas^)
    var mode = case_data.text("mode")
    var x = case_data.array[dtype]("x")
    var y = case_data.array[dtype]("y")
    var scoring = Optional[String](None)
    if case_data.has("scoring"):
        scoring = case_data.text("scoring")
    var scorer = Optional[ValidationScorer](None)
    if case_data.has("callable"):
        scorer = ValidationScorer(0.25, False)
    var model = RidgeCV[dtype, ValidationScorer](
        candidate_grid^,
        fit_intercept=case_data.flag("intercept"),
        scoring=scoring^,
        scorer=scorer^,
        cv=read_cv(case_data, x.shape[0]),
        gcv_mode=Optional(mode.copy()) if mode != "none" else None,
        store_cv_results=case_data.flag("store"),
        alpha_per_target=case_data.flag("per_target"),
    )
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


def run_classifier[dtype: DType, label_dtype: DType = DType.int64](case_data: Fixture) raises:
    var class_weight = Optional[ClassWeight](None)
    if case_data.has("class_weight"):
        if case_data.text("class_weight") == "balanced":
            class_weight = ClassWeight.balanced_weights()
        else:
            var values = Dict[Int, Float64]()
            values[-7] = 0.5
            values[3] = 1.7
            class_weight = ClassWeight.explicit(values^)
    var x = case_data.array[dtype]("x")
    var y = case_data.array[label_dtype]("y")
    var alphas = case_data.arrays["alphas"].values.copy()
    var scoring = Optional[String](None)
    if case_data.has("scoring"):
        scoring = case_data.text("scoring")
    var scorer = Optional[ClassifierValidationScorer](None)
    if case_data.has("callable"):
        scorer = ClassifierValidationScorer(0.5, False)
    var model = RidgeClassifierCV[dtype, label_dtype, ClassifierValidationScorer](
        ScalarOrVector(alphas^), fit_intercept=case_data.flag("intercept"),
        class_weight=class_weight^, store_cv_results=case_data.flag("store"),
        cv=read_cv(case_data, x.shape[0]), scoring=scoring^, scorer=scorer^,
    )
    if case_data.has("scalar_weight"):
        _ = model.fit(x, y, sample_weight=case_data.number("scalar_weight"))
    elif case_data.has("weights"):
        _ = model.fit(x, y, sample_weight=case_data.array[dtype]("weights"))
    else:
        _ = model.fit(x, y)
    var result = ResultLine(case_data.id)
    result.add("coef", model.coef_)
    result.add("intercept", model.intercept_)
    result.add("classes", model.classes_)
    result.add("predictions", model.predict(x))
    result.add("decision", model.decision_function(x))
    result.scalar("alpha", model.alpha_)
    result.scalar("best_score", model.best_score_)
    result.scalar("score", model.score(x, y))
    result.integer("features", model.n_features_in_)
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
            if case_data.has("boolean"):
                if case_data.bits == 32:
                    run_classifier[DType.float32, DType.bool](case_data)
                else:
                    run_classifier[DType.float64, DType.bool](case_data)
            elif case_data.has("classifier"):
                if case_data.bits == 32:
                    run_classifier[DType.float32](case_data)
                else:
                    run_classifier[DType.float64](case_data)
            elif case_data.bits == 32:
                run[DType.float32](case_data)
            else:
                run[DType.float64](case_data)
        except error:
            report_error(case_data.id, error)
