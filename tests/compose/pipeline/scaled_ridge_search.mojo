"""Cross-validation and grid-search regression for a dense scaler pipeline."""

from moxie.linear_model import Ridge
from moxie.model_selection import (
    DenseSupervisedAdapter, ErrorPolicy, GridSearchCV, cross_val_score,
)
from moxie.pipeline import Pipeline
from moxie.preprocessing import StandardScaler
from numojo import Item, NDArray, Shape, zeros
from parity_io import ResultLine
from std.testing import assert_equal, assert_false, assert_raises

from mixed_ridge import vector

comptime Model = Pipeline[StandardScaler[], Ridge[]]
comptime Adapter = DenseSupervisedAdapter[Model]


def apply_alpha(mut model: Model, params: Dict[String, Float64]) raises:
    var config = model.get_params()
    config.estimator.alpha = params["ridge__alpha"]
    _ = model.set_params(config)


def reject_scaled_fit(
    scaler: StandardScaler[], context: StandardScaler[].FitContext,
    X: NDArray[DType.float64],
    y: Optional[NDArray[DType.float64]], sample_weight: Optional[NDArray[DType.float64]],
    scalar_weight: Optional[Float64],
) raises:
    if context.phase == "teardown":
        assert_equal(scaler.n_features_in_, 2)
        raise Error("scaler teardown reached through cross-validation")


def main() raises:
    var train = vector([10, 0, 20, 1, 30, 0, 40, 3, 50, 2, 60, 1, 70, 0, 80, 4, 90, 2]).reshape(
        Shape(9, 2)
    )
    var test = vector([15, 2, 95, 1]).reshape(Shape(2, 2))
    var y = vector([1, 5, 4, 12, 11, 9, 10, 20, 17])
    var model = Model(StandardScaler(), Ridge(), transformer_name="scale", estimator_name="ridge")
    var adapter = Adapter(apply_alpha, n_splits=3)
    var error_score = ErrorPolicy(True, 0)
    _ = model.transformer.set_lifecycle_callbacks(reject_scaled_fit)
    with assert_raises(contains="scaler teardown reached through cross-validation"):
        _ = cross_val_score[Adapter](model, train, y, adapter, error_score=error_score)
    _ = model.transformer.set_callbacks()
    var result = ResultLine("scaled_ridge_search")
    result.add("cv", cross_val_score[Adapter](model, train, y, adapter, error_score=error_score))

    var grid = Dict[String, List[Float64]]()
    grid["ridge__alpha"] = [25.0, 1.0, 0.1]
    var search = GridSearchCV[Adapter](model, grid, adapter, error_score=error_score)
    _ = search.fit(train, y)
    assert_false(model.__sklearn_is_fitted__())
    assert_false(model.transformer.__sklearn_is_fitted__())
    assert_equal(model.estimator.alpha, 1.0)
    assert_equal(search.n_features_in_(), 2)
    assert_equal(search.best_index_(), 2)
    var results = search.cv_results_()
    var scores = zeros[DType.float64](Shape(3, 3))
    for candidate in range(3):
        for fold in range(3):
            scores[Item(candidate, fold)] = results.scores.test_scores.item(candidate, fold, 0)
    result.add("candidate_scores", scores)
    result.scalar("best_index", Float64(search.best_index_()))
    result.scalar("best_alpha", search.best_params_()["ridge__alpha"])
    result.scalar("best_score", search.best_score_())
    result.add("predict", search.predict(test))
    result.emit()
