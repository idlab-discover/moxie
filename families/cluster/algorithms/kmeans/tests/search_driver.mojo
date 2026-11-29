from moxie.base import clone
from moxie.cluster import KMeans
from moxie.model_selection import (
    DenseUnsupervisedSearchAdapter,
    ErrorPolicy,
    GridSearchCV,
    ParameterGrid,
    cross_val_score,
)
from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises


def apply_cluster_count[dtype: DType](
    mut model: KMeans[dtype], values: Dict[String, Int],
) raises:
    for entry in values.items():
        if entry.key != "n_clusters":
            raise Error("ValueError: unknown search parameter " + entry.key)
        _ = model.set_params(n_clusters=entry.value)


def check_search[dtype: DType](name: String) raises:
    comptime Adapter = DenseUnsupervisedSearchAdapter[KMeans[dtype], dtype, Int]
    var X = NDArray[dtype](Shape(19, 2))
    for row in range(X.shape[0]):
        X[Item(row, 0)] = Scalar[dtype](32 * (row % 3) + row % 7) * 0.25
        X[Item(row, 1)] = Scalar[dtype](24 * (row % 3) + row % 5) * 0.125

    var model = KMeans[dtype](3, n_init=1, random_state=0)
    var grid = Dict[String, List[Int]]()
    grid["n_clusters"] = [2, 3, 4]
    var adapter = Adapter(apply_cluster_count[dtype])
    var error_policy = ErrorPolicy(True, 0)
    var search = GridSearchCV[Adapter](model, grid, adapter, error_score=error_policy)
    with assert_raises(contains="NotFittedError"):
        _ = search.predict(X)

    _ = search.fit(X, None)
    assert_equal(search.n_splits_(), 5)
    var results = search.cv_results_()
    assert_equal(results.scores.test_scores.ndim, 3)
    assert_equal(results.scores.test_scores.shape[0], 3)
    assert_equal(results.scores.test_scores.shape[1], 5)
    assert_equal(results.scores.test_scores.shape[2], 1)
    assert_equal(results.mean_test_score.ndim, 2)
    assert_equal(results.mean_test_score.shape[0], 3)
    assert_equal(results.mean_test_score.shape[1], 1)

    print(name, "winner", search.best_index_(), search.best_params_()["n_clusters"],
          search.best_score_())
    for candidate in range(len(results.params)):
        print(name, "candidate", results.params[candidate]["n_clusters"],
              results.mean_test_score.item(candidate, 0),
              results.std_test_score.item(candidate, 0),
              results.rank_test_score.item(candidate, 0))
        for fold in range(search.n_splits_()):
            print(name, "fold", candidate, fold,
                  results.scores.test_scores.item(candidate, fold, 0))

    ref best = search.best_estimator_()
    assert_equal(best.get_params().n_clusters, search.best_params_()["n_clusters"])
    var predictions = search.predict(X)
    assert_equal(predictions.ndim, 1)
    assert_equal(predictions.size, X.shape[0])
    for row in range(predictions.size):
        assert_equal(predictions.item(row), best.labels_.item(row))
        print(name, "prediction", predictions.item(row))
    print(name, "refit", search.score(X, None, metadata=None), best.inertia_)

    var default_cv = cross_val_score(model, X, error_score=error_policy)
    var three_fold_cv = cross_val_score(model, X, cv=3, error_score=error_policy)
    assert_equal(default_cv.ndim, 1)
    assert_equal(default_cv.size, 5)
    assert_equal(three_fold_cv.size, 3)
    for fold in range(default_cv.size):
        assert_equal(default_cv.item(fold), results.scores.test_scores.item(1, fold, 0))
        print(name, "cv5", default_cv.item(fold))
    for fold in range(three_fold_cv.size):
        print(name, "cv3", three_fold_cv.item(fold))
    assert_false(model.__sklearn_is_fitted__())

    var fresh = clone(search)
    assert_false(fresh.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = fresh.cv_results_()
    _ = fresh.fit(X, None)
    assert_equal(fresh.best_index_(), search.best_index_())
    assert_equal(fresh.best_score_(), search.best_score_())
    grid["n_clusters"] = [2]
    fresh.set_params(param_grid=ParameterGrid[Int](grid))
    _ = fresh.fit(X, None)
    assert_equal(len(fresh.cv_results_().params), 1)
    assert_equal(fresh.best_params_()["n_clusters"], 2)
    assert_equal(fresh.best_estimator_().cluster_centers_.shape[0], 2)
    assert_equal(len(search.cv_results_().params), 3)
    grid = {"unknown": [2]}
    var invalid = GridSearchCV[Adapter](model, grid, adapter, error_score=error_policy)
    with assert_raises(contains="unknown search parameter"):
        _ = invalid.fit(X, None)


def main() raises:
    check_search[DType.float32]("float32")
    check_search[DType.float64]("float64")
