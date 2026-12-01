"""Dense projection pipelines through the typed CV and search adapters."""
from moxie.linear_model import RidgeClassifier
from moxie.model_selection import (
    DenseSupervisedAdapter,
    GridSearchCV,
    IndexArray,
    cross_val_score,
)
from moxie.pipeline import Pipeline
from moxie.random_projection import SparseRandomProjection
from std.testing import assert_equal, assert_false, assert_true
from test_composition import data, labels, same

comptime Model = Pipeline[SparseRandomProjection[], RidgeClassifier[]]
comptime Adapter = DenseSupervisedAdapter[Model, IndexArray]
comptime COMPONENTS_KEY = "sparserandomprojection__n_components"


def configure(mut model: Model, params: Dict[String, Float64]) raises:
    var config = model.get_params()
    config.transformer.n_components = Int(params[COMPONENTS_KEY])
    _ = model.set_params(config)


def main() raises:
    var x = data[DType.float64](30, 0)
    var y = labels(30, 0)
    var pipe = Model(SparseRandomProjection(12, random_state=0), RidgeClassifier())
    var adapter = Adapter(configure, classifier=True)
    var scores = cross_val_score[Adapter](pipe, x, y, adapter)
    assert_equal(scores.size, 5)
    for i in range(scores.size):
        var score = scores.unsafe_get(i)
        assert_true(score >= 0.0 and score <= 1.0)
    assert_false(pipe.__sklearn_is_fitted__())
    var grid = Dict[String, List[Float64]]()
    grid[COMPONENTS_KEY] = [41.0]
    var search = GridSearchCV[Adapter](pipe, grid, adapter)
    _ = search.fit(x, y)
    assert_false(pipe.__sklearn_is_fitted__())
    assert_equal(search.n_splits_(), 5)
    ref best = search.best_estimator_()
    assert_equal(best.transformer.n_components_, 41)
    assert_equal(len(best.transformer.fit_warnings), 1)
    assert_equal(best.transformer.fit_warnings[0].category, "DataDimensionalityWarning")
    var config = pipe.get_params()
    config.transformer.n_components = 41
    _ = pipe.set_params(config)
    _ = pipe.fit(x, y)
    same(search.predict(x), pipe.predict(x))
    print("Projection pipeline passed five-fold cross-validation and grid search")
