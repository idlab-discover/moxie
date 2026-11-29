"""Contracts and parity driver for the three-argument pipeline factories."""
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.base import clone
from moxie.decomposition import PCA
from moxie.decomposition._pca import ComponentCount
from moxie.linear_model import LinearRegression
from moxie.model_selection import DenseSupervisedAdapter, ErrorPolicy, GridSearchCV, cross_val_score
from moxie.pipeline import Pipeline, make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArray, Shape
from parity_io import Fixture, ResultLine, fixture_lines


comptime PCR[dtype: DType] = Pipeline[
    StandardScaler[dtype], Pipeline[PCA[dtype], LinearRegression[dtype]],
]


def apply_pcr_params[dtype: DType](mut model: PCR[dtype], params: Dict[String, Int]) raises:
    for name in params.keys():
        if name != "pca__n_components":
            raise Error("ValueError: Invalid pipeline parameter " + name)
        var config = model.get_flat_step_params[PCA[dtype]]("pca")
        config.n_components = ComponentCount(params[name])
        _ = model.set_flat_step_params[PCA[dtype]]("pca", config)


def check_pcr_search[dtype: DType](
    X: NDArray[dtype], y: NDArray[dtype], query: NDArray[dtype], mut result: ResultLine,
) raises:
    comptime Adapter = DenseSupervisedAdapter[PCR[dtype], NDArray[dtype], dtype, Int]
    var model = make_pipeline(
        StandardScaler[dtype](), PCA[dtype](2, svd_solver="full"), LinearRegression[dtype](),
    )
    var adapter = Adapter(apply_pcr_params[dtype])
    var scores = cross_val_score[Adapter](model, X, y, adapter, error_score=ErrorPolicy(True, 0))
    result.add("pcr_cv", scores)
    var grid = Dict[String, List[Int]]()
    grid["pca__n_components"] = [3, 1, 2]
    var search = GridSearchCV[Adapter](model, grid, adapter, error_score=ErrorPolicy(True, 0))
    _ = search.fit(X, y)
    assert_false(model.__sklearn_is_fitted__())
    assert_equal(model.get_flat_step_params[PCA[dtype]]("pca").n_components[Int], 2)

    var results = search.cv_results_()
    assert_equal(results.scores.test_scores.shape, Shape(3, 5, 1))
    var fold_scores = results.scores.test_scores.reshape(Shape(3, 5))
    for candidate in range(len(results.params)):
        var count = results.params[candidate]["pca__n_components"]
        result.integer(String("pcr_candidate_", candidate), count)
        if count == 2:
            for fold in range(scores.size):
                assert_equal(fold_scores.item(candidate, fold), scores.item(fold))
    result.add("pcr_grid_folds", fold_scores)
    result.add("pcr_grid_means", results.mean_test_score)
    result.add("pcr_grid_ranks", results.rank_test_score)
    result.integer("pcr_grid_best_index", search.best_index_())
    var rank = search.best_params_()["pca__n_components"]
    result.integer("pcr_grid_best_rank", rank)
    ref fitted_pca = search.best_estimator_().flat_steps().named_step[PCA[dtype]]("pca")
    assert_equal(fitted_pca.n_components_, rank)
    assert_equal(fitted_pca.n_samples_, X.shape[0])
    var prediction: NDArray[dtype] = search.predict(query)
    result.add("pcr_grid_predict", prediction)
    result.scalar("pcr_grid_refit_score", search.score(X, y))


def check[dtype: DType](fixture: Fixture) raises:
    var X = fixture.array[dtype]("X")
    var y = fixture.array[dtype]("y")
    var query = fixture.array[dtype]("query")
    var pipe = make_pipeline(
        StandardScaler[dtype](), PCA[dtype](2, svd_solver="full"), LinearRegression[dtype](),
    )
    assert_equal(len(pipe), 2)
    assert_equal(pipe.estimator_name, "tail")
    with assert_raises(contains="NotFittedError"):
        _ = pipe.predict(query)
    assert_false(pipe.flat_slice[stop=-1]().__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = pipe.flat_slice[stop=-1]().transform(query)
    _ = pipe.fit(X, y)
    var steps = pipe.flat_steps()
    var names = steps.names()
    assert_equal(len(steps), 3)
    print("names", fixture.id, names[0], names[1], names[2])

    ref fitted_pca = steps.named_step[PCA[dtype]]("pca")
    assert_equal(fitted_pca.components_.value().shape, Shape(2, X.shape[1]))
    assert_true(Pointer(to=steps.step[1]()) == Pointer(to=fitted_pca))
    assert_true(Pointer(to=steps.step[-2]()) == Pointer(to=pipe.estimator.transformer))
    assert_equal(steps.step[-3]().get_n_features_in(), X.shape[1])
    assert_equal(steps.step[-1]().n_features_in_, 2)
    with assert_raises(contains="KeyError: no pipeline step named 'tail'"):
        _ = steps.named_step[PCA[dtype]]("tail")
    with assert_raises(contains="TypeError: pipeline step 'pca' has a different type"):
        _ = steps.named_step[StandardScaler[dtype]]("pca")
    with assert_raises(contains="TypeError: pipeline step 'standardscaler' has a different type"):
        _ = steps.named_step[PCA[dtype]]("standardscaler")
    var fresh = clone(pipe)
    assert_false(fresh.transformer.__sklearn_is_fitted__())
    assert_false(fresh.estimator.transformer.__sklearn_is_fitted__())
    assert_false(fresh.estimator.estimator.__sklearn_is_fitted__())
    var live_prefix = fresh.flat_slice[stop=-1]()
    assert_false(live_prefix.__sklearn_is_fitted__())
    var params = fresh.get_flat_step_params[PCA[dtype]]("pca", deep=False)
    params.n_components = ComponentCount(1)
    for name in ["tail", "missing"]:
        with assert_raises(contains="KeyError: no pipeline step named"):
            _ = fresh.get_flat_step_params[PCA[dtype]](name)
        with assert_raises(contains="KeyError: no pipeline step named"):
            _ = fresh.set_flat_step_params[PCA[dtype]](name, params)
    with assert_raises(contains="TypeError: pipeline step 'pca' has a different type"):
        _ = fresh.get_flat_step_params[StandardScaler[dtype]]("pca")
    with assert_raises(contains="TypeError: pipeline step 'standardscaler' has a different type"):
        _ = fresh.set_flat_step_params[PCA[dtype]]("standardscaler", params)
    with assert_raises(contains="TypeError: pipeline step 'linearregression' has a different type"):
        _ = fresh.set_flat_step_params[PCA[dtype]]("linearregression", params)
    _ = fresh.set_flat_step_params[PCA[dtype]]("pca", params).fit(X, y)
    assert_true(live_prefix.__sklearn_is_fitted__())
    assert_equal(live_prefix.transform(query).shape, Shape(query.shape[0], 1))
    assert_equal(fresh.estimator.transformer.components_.value().shape, Shape(1, X.shape[1]))
    assert_equal(fitted_pca.components_.value().shape, Shape(2, X.shape[1]))

    var prediction: NDArray[dtype] = pipe.predict(query)
    var result = ResultLine(fixture.id)
    check_pcr_search(X, y, query, result)
    result.add("predict", prediction)
    result.add("refit_predict", fresh.predict(query))
    result.scalar("score", pipe.score(X, y))
    result.integer("width", pipe.n_features_in_())

    var prefix = pipe.flat_slice[start=-99, stop=-1]()
    var tail = pipe.flat_slice[1, 99]()
    var last = pipe.flat_slice[-1]()
    var empty = pipe.flat_slice[2, 1]()
    assert_equal(len(prefix), 2)
    assert_equal(len(tail), 2)
    assert_equal(len(last), 1)
    assert_equal(len(empty), 0)
    assert_equal(len(pipe.flat_slice[]()), 3)
    assert_true(prefix.__sklearn_is_fitted__())
    assert_true(empty.__sklearn_is_fitted__())
    assert_true(Pointer(to=prefix.step[-1]()) == Pointer(to=fitted_pca))
    assert_true(Pointer(to=tail.named_step[PCA[dtype]]("pca")) == Pointer(to=fitted_pca))
    with assert_raises(contains="KeyError: no pipeline slice step named 'linearregression'"):
        _ = prefix.named_step[LinearRegression[dtype]]("linearregression")
    with assert_raises(contains="TypeError: pipeline step 'pca' has a different type"):
        _ = prefix.named_step[StandardScaler[dtype]]("pca")
    var prefix_features = prefix.get_feature_names_out()
    assert_equal(len(prefix_features), 2)
    print("prefix_features", fixture.id, prefix_features[0], prefix_features[1])
    var sliced_prefix: NDArray[dtype] = prefix.transform(query)
    var sliced_tail: NDArray[dtype] = tail.predict(pipe.flat_slice[stop=1]().transform(query))
    result.add("pcr_prefix", sliced_prefix)
    result.add("pcr_tail", sliced_tail)
    result.add("pcr_last", last.predict(sliced_prefix))
    result.add("pcr_full", pipe.flat_slice[]().predict(query))

    var duplicate = make_pipeline(
        StandardScaler[dtype](), StandardScaler[dtype](), LinearRegression[dtype](),
    )
    var duplicate_names = duplicate.flat_steps().names()
    print("duplicates", fixture.id, duplicate_names[0], duplicate_names[1], duplicate_names[2])
    var duplicate_steps = duplicate.flat_steps()
    duplicate.transformer_name = "scale"
    assert_equal(duplicate_steps.names()[0], "scale")
    assert_true(Pointer(to=duplicate_steps.named_step[StandardScaler[dtype]]("scale")) == Pointer(to=duplicate.transformer))
    var scaler_params = duplicate.get_flat_step_params[StandardScaler[dtype]]("scale")
    scaler_params.with_mean = False
    _ = duplicate.set_flat_step_params[StandardScaler[dtype]]("scale", scaler_params)
    assert_false(duplicate.transformer.with_mean)
    assert_true(duplicate.estimator.transformer.with_mean)
    duplicate.transformer_name = "standardscaler-2"
    assert_true(duplicate.get_flat_step_params[StandardScaler[dtype]]("standardscaler-2").with_mean)
    scaler_params.with_std = False
    _ = duplicate.set_flat_step_params[StandardScaler[dtype]]("standardscaler-2", scaler_params)
    assert_true(duplicate.transformer.with_std)
    assert_false(duplicate.estimator.transformer.with_std)

    var reducer = make_pipeline(
        StandardScaler[dtype](with_std=False), StandardScaler[dtype](with_mean=False),
        PCA[dtype](2, svd_solver="full"),
    )
    with assert_raises(contains="NotFittedError"):
        _ = reducer.transform(query)
    var training = reducer.fit_transform(X, None)
    assert_equal(training.shape, Shape(X.shape[0], 2))
    var projected = reducer.transform(query)
    assert_equal(projected.shape, Shape(query.shape[0], 2))
    var reducer_steps = reducer.flat_steps()
    var reducer_names = reducer_steps.names()
    print("reducer_names", fixture.id, reducer_names[0], reducer_names[1], reducer_names[2])
    assert_equal(reducer_steps.named_step[StandardScaler[dtype]]("standardscaler-1").with_std, False)
    assert_equal(reducer_steps.named_step[StandardScaler[dtype]]("standardscaler-2").with_mean, False)
    assert_equal(reducer_steps.step[2]().components_.value().shape, Shape(2, X.shape[1]))
    var features = reducer.get_feature_names_out()
    assert_equal(len(features), 2)
    print("reducer_features", fixture.id, features[0], features[1])

    var reducer_clone = clone(reducer)
    assert_false(reducer_clone.transformer.__sklearn_is_fitted__())
    assert_false(reducer_clone.estimator.transformer.__sklearn_is_fitted__())
    assert_false(reducer_clone.estimator.estimator.__sklearn_is_fitted__())
    var reducer_params = reducer_clone.get_flat_step_params[PCA[dtype]]("pca")
    reducer_params.n_components = ComponentCount(1)
    _ = reducer_clone.set_flat_step_params[PCA[dtype]]("pca", reducer_params).fit(X, None)

    result.add("reducer_training", training)
    result.add("reducer_transform", projected)
    result.add("reducer_inverse", reducer.inverse_transform(projected))
    result.scalar("reducer_score", reducer.score(query, None))
    result.integer("reducer_width", reducer.n_features_in_())
    result.add("reducer_refit", reducer_clone.transform(query))
    var reducer_middle: NDArray[dtype] = reducer.flat_slice[1, 2]().transform(query)
    result.add("reducer_middle", reducer_middle)
    result.add("reducer_prefix", reducer.flat_slice[stop=-1]().transform(query))
    result.add("reducer_full", reducer.flat_slice[]().transform(query))
    result.emit()


def main() raises:
    for line in fixture_lines():
        var fixture = Fixture(line)
        if fixture.bits == 32:
            check[DType.float32](fixture)
        else:
            check[DType.float64](fixture)
