"""Exercise named dense regression scoring with independent fit and score weights."""
from std.testing import assert_equal, assert_false, assert_raises

from moxie import DummyRegressor
from moxie.base import clone
from moxie.metrics import NamedScorer, check_scoring, get_scorer
from moxie.model_selection import DenseSupervisedAdapter, ErrorPolicy, GridSearchCV, KFold
from moxie.model_selection import cross_val_score, cross_validate
from numojo import Item, NDArray, Shape, Strides


def configure_constant[dtype: DType](mut model: DummyRegressor[dtype], params: Dict[String, Float64]) raises:
    _ = model.set_params(constant=Scalar[dtype](params["constant"]))


def check_group[dtype: DType](
    model: DummyRegressor[dtype], X: NDArray[dtype], y: NDArray[dtype],
    mut fit_weight: NDArray[dtype], mut score_weight: NDArray[dtype], names: List[String],
    kind: String,
) raises:
    comptime Model = DummyRegressor[dtype]
    comptime Adapter = DenseSupervisedAdapter[
        Model, NDArray[dtype], dtype=dtype, S=NamedScorer[Model, dtype],
    ]
    var group = check_scoring[Model, dtype](model, names)
    var result = cross_validate[Adapter](
        model, X, y, Adapter(), scoring=names.copy(), cv=KFold(3),
        fit_metadata=fit_weight.view(), score_metadata=score_weight.view(),
        error_score=ErrorPolicy(True, 0),
    )
    assert_equal(len(result.scores.metric_names), len(names))
    assert_false(model.__sklearn_is_fitted__())
    var fitted = clone(model)
    _ = fitted.fit(X, y, sample_weight=fit_weight)
    var direct = group.score(fitted, X, y, score_weight.view())
    for metric in range(len(names)):
        var name = names[metric].copy()
        assert_equal(result.scores.metric_names[metric], name)
        print(kind + "_direct_" + name, direct[name])
        print(
            kind + "_cv_" + name,
            result.scores.test_scores[Item(0, 0, metric)],
            result.scores.test_scores[Item(0, 1, metric)],
            result.scores.test_scores[Item(0, 2, metric)],
        )


def check_regression_scorers[dtype: DType]() raises:
    comptime Dense = NDArray[dtype]
    comptime Model = DummyRegressor[dtype]
    comptime Scorer = NamedScorer[Model, dtype]
    comptime Adapter = DenseSupervisedAdapter[Model, Dense, dtype=dtype, S=Scorer]
    var model = Model()
    var X = Dense(Shape(12, 1))
    var y = Dense(Shape(12, 2))
    var single = Dense(Shape(12))
    var fit_weight = Dense(Shape(12))
    var backing = Dense(Shape(12))
    for i in range(12):
        X[Item(i, 0)] = Scalar[dtype](i)
        single[Item(i)] = Scalar[dtype]((i * i + i) % 13 + 1)
        y[Item(i, 0)] = single[Item(i)]
        y[Item(i, 1)] = Scalar[dtype](12 + 2 * (i % 3) - i)
        fit_weight[Item(i)] = Scalar[dtype](i % 5 + 1)
        backing[Item(11 - i)] = Scalar[dtype](i % 3 + 1)
    var score_weight = backing.view_with_layout(Shape(12), Strides(-1), 11)
    var names: List[String] = [
        "r2", "explained_variance", "neg_mean_absolute_error", "neg_mean_squared_error",
        "neg_root_mean_squared_error", "neg_median_absolute_error",
        "d2_absolute_error_score", "neg_mean_absolute_percentage_error",
        "neg_mean_squared_log_error", "neg_root_mean_squared_log_error",
    ]
    var kind = "float32" if dtype == DType.float32 else "float64"
    check_group[dtype](model, X, y, fit_weight, score_weight, names, kind)
    check_group[dtype](
        model, X, single, fit_weight, score_weight,
        ["neg_mean_poisson_deviance", "neg_mean_gamma_deviance"], kind,
    )
    _ = model.fit(X, y, sample_weight=fit_weight)

    var max_scorer = get_scorer[Model, dtype]("neg_max_error")
    with assert_raises(contains="single output"):
        _ = max_scorer.score(model, X, y, None)
    with assert_raises(contains="does not accept sample_weight"):
        _ = max_scorer.score(model, X, y, score_weight.view())
    with assert_raises(contains="NotFittedError"):
        _ = max_scorer.score(Model(), X, single, None)
    _ = model.fit(X, single, sample_weight=fit_weight)
    print(kind + "_direct_neg_max_error", max_scorer.score(model, X, single, None))
    var max_cv = cross_val_score[Adapter](
        model, X, single, Adapter(), scoring="neg_max_error", cv=KFold(3),
        fit_metadata=fit_weight.view(), score_metadata=None,
        error_score=ErrorPolicy(True, 0),
    )
    print(
        kind + "_cv_neg_max_error",
        max_cv[Item(0)], max_cv[Item(1)], max_cv[Item(2)],
    )

    comptime if dtype == DType.float64:
        comptime Grid = GridSearchCV[Adapter]
        var candidates: Dict[String, List[Float64]] = {"constant": [1.0, 6.0]}
        var search = Grid(
            Model(strategy="constant"), candidates, Adapter(configure_constant[dtype], n_splits=3),
            scoring="neg_mean_gamma_deviance", error_score=ErrorPolicy(True, 0),
        )
        _ = search.fit(X, single, fit_weight.view(), score_weight.view())
        var results = search.cv_results_()
        print(
            kind + "_search_mean",
            results.mean_test_score[Item(0, 0)], results.mean_test_score[Item(1, 0)],
        )
        print(kind + "_search_best", search.best_index_())
        print(kind + "_search_refit", search.score(X, single, metadata=score_weight.view()))


def main() raises:
    check_regression_scorers[DType.float64]()
    check_regression_scorers[DType.float32]()
