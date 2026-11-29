"""Exercise targetless CV and grid search with real unsupervised estimators."""
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.decomposition import FactorAnalysis, LatentDirichletAllocation, PCA
from moxie.decomposition._pca import ComponentCount
from moxie.model_selection import (
    DenseUnsupervisedAdapter, DenseUnsupervisedSearchAdapter, ErrorPolicy,
    GridSearchCV, GroupKFold, IndexArray, IndexSplit, KFold, StratifiedKFold,
    cross_val_score, cross_validate,
)
from moxie.neighbors import KernelDensity
from moxie.pipeline import UnsupervisedPipeline, make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import Item, NDArray, Shape, zeros
from decomposition_testing import emit, emit_scalar, read_matrix


def apply_rank[dtype: DType](mut model: PCA[dtype], params: Dict[String, Int]) raises:
    for name in params.keys():
        if name != "n_components":
            raise Error("ValueError: Invalid parameter " + name + " for estimator PCA")
        _ = model.set_params(n_components=ComponentCount(params[name]))


def evaluate_search[dtype: DType](X: NDArray[dtype]) raises:
    comptime Adapter = DenseUnsupervisedSearchAdapter[PCA[dtype], dtype, Int]
    var model = PCA[dtype](svd_solver="full")
    var grid = Dict[String, List[Int]]()
    grid["n_components"] = [2, 1, 3]
    var search = GridSearchCV[Adapter](
        model, grid, Adapter(apply_rank[dtype]), error_score=ErrorPolicy(True, 0),
    )
    with assert_raises(contains="NotFittedError"):
        _ = search.best_estimator_()
    _ = search.fit(X, None)
    assert_false(model.__sklearn_is_fitted__())

    var results = search.cv_results_()
    assert_equal(results.scores.test_scores.shape, Shape(3, 5, 1))
    for candidate in range(len(results.params)):
        var count = results.params[candidate]["n_components"]
        emit_scalar("grid_candidates", Float64(count))
        var scores = cross_val_score(PCA[dtype](count, svd_solver="full"), X)
        for fold in range(scores.size):
            assert_equal(results.scores.test_scores.item(candidate, fold, 0), scores.item(fold))
    emit("grid_fold_scores", results.scores.test_scores)
    emit("grid_mean_scores", results.mean_test_score)
    emit("grid_ranks", results.rank_test_score)
    emit_scalar("grid_best_index", Float64(search.best_index_()))
    var best_count = search.best_params_()["n_components"]
    emit_scalar("grid_best_count", Float64(best_count))
    ref refitted = search.best_estimator_()
    assert_equal(refitted.n_samples_, X.shape[0])
    assert_equal(refitted.components_.value().shape, Shape(best_count, X.shape[1]))
    emit_scalar("grid_refit_score", refitted.score(X))
    var projected = search.transform(X)
    assert_equal(projected.shape, Shape(X.shape[0], best_count))
    emit("grid_transform", projected)

    var invalid_grid = Dict[String, List[Int]]()
    invalid_grid["unknown_rank"] = [2]
    var invalid_search = GridSearchCV[Adapter](
        model, invalid_grid, Adapter(apply_rank[dtype]), error_score=ErrorPolicy(True, 0),
    )
    with assert_raises(contains="Invalid parameter unknown_rank for estimator PCA"):
        _ = invalid_search.fit(X, None)


comptime ReductionPipeline[dtype: DType] = UnsupervisedPipeline[
    StandardScaler[dtype], UnsupervisedPipeline[StandardScaler[dtype], PCA[dtype]],
]


def apply_pipeline_rank[dtype: DType](
    mut model: ReductionPipeline[dtype], params: Dict[String, Int],
) raises:
    for name in params.keys():
        if name != "pca__n_components":
            raise Error("ValueError: Invalid pipeline parameter " + name)
        var config = model.get_flat_step_params[PCA[dtype]]("pca")
        config.n_components = ComponentCount(params[name])
        _ = model.set_flat_step_params[PCA[dtype]]("pca", config)


def evaluate_pipeline_search[dtype: DType](X: NDArray[dtype]) raises:
    comptime Adapter = DenseUnsupervisedSearchAdapter[ReductionPipeline[dtype], dtype, Int]
    var model = make_pipeline(
        StandardScaler[dtype](with_std=False), StandardScaler[dtype](with_mean=False),
        PCA[dtype](2, svd_solver="full"),
    )
    emit("pipeline_cv", cross_val_score(model, X))
    emit("pipeline_shuffled_cv", cross_val_score(
        model, X, cv=KFold(4, shuffle=True, random_state=42),
    ))
    var grid = Dict[String, List[Int]]()
    grid["pca__n_components"] = [3, 1, 2]
    var search = GridSearchCV[Adapter](
        model, grid, Adapter(apply_pipeline_rank[dtype]), error_score=ErrorPolicy(True, 0),
    )
    _ = search.fit(X, None)
    assert_false(model.__sklearn_is_fitted__())
    var original = model.get_flat_step_params[PCA[dtype]]("pca")
    assert_equal(original.n_components[Int], 2)
    var results = search.cv_results_()
    assert_equal(results.scores.test_scores.shape, Shape(3, 5, 1))
    for candidate in results.params:
        emit_scalar("pipeline_grid_candidates", Float64(candidate["pca__n_components"]))
    emit("pipeline_grid_fold_scores", results.scores.test_scores)
    emit("pipeline_grid_mean_scores", results.mean_test_score)
    emit("pipeline_grid_ranks", results.rank_test_score)
    emit_scalar("pipeline_grid_best_index", Float64(search.best_index_()))
    var best_count = search.best_params_()["pca__n_components"]
    emit_scalar("pipeline_grid_best_count", Float64(best_count))
    ref refitted = search.best_estimator_()
    ref fitted_pca = refitted.flat_steps().named_step[PCA[dtype]]("pca")
    assert_equal(fitted_pca.n_samples_, X.shape[0])
    assert_equal(fitted_pca.n_components_, best_count)
    emit_scalar("pipeline_grid_refit_score", refitted.score(X))
    var projected = search.transform(X)
    assert_equal(projected.shape, Shape(X.shape[0], best_count))
    emit("pipeline_grid_transform", projected)


def lda_perplexity_score[dtype: DType](
    model: LatentDirichletAllocation[dtype], X_test: NDArray[dtype],
) raises -> Float64:
    return -model.perplexity(X_test)


def failing_lda_score[dtype: DType](
    model: LatentDirichletAllocation[dtype], X_test: NDArray[dtype],
) raises -> Float64:
    raise Error("test scorer failed")


def evaluate[dtype: DType](X: NDArray[dtype]) raises:
    var model = PCA[dtype](2, svd_solver="full")
    var default_scores = cross_val_score(model, X)
    assert_equal(default_scores.shape, Shape(5))
    emit("pca_default", default_scores)
    emit("pca_three", cross_val_score(model, X, cv=3))
    var default_result = cross_validate(model, X)
    assert_equal(default_result.scores.test_scores.shape, Shape(1, 5, 1))
    assert_equal(default_result.scores.metric_names[0], "score")
    assert_false(Bool(default_result.scores.train_scores))
    assert_false(Bool(default_result.estimators))
    assert_false(Bool(default_result.indices))
    for fold in range(default_scores.size):
        assert_equal(default_result.scores.test_scores.item(0, fold, 0), default_scores.item(fold))
    assert_false(model.__sklearn_is_fitted__())

    comptime Adapter = DenseUnsupervisedAdapter[PCA[dtype], dtype]
    var adapter = Adapter(4)
    var folds = adapter.default_cv(X, None)
    var reordered = List[IndexSplit]()
    reordered.append(folds[3].copy())
    reordered.append(folds[0].copy())
    _ = model.fit(X)
    var previous_score = model.score(X)
    var scores = cross_val_score(model, X, cv=reordered)
    assert_equal(scores.shape, Shape(2))
    emit("pca_explicit", scores)
    assert_true(model.__sklearn_is_fitted__())
    assert_equal(model.score(X), previous_score)

    var fa = FactorAnalysis[dtype](2, svd_method="lapack")
    emit("fa", cross_val_score(fa, X))
    var groups = IndexArray(Shape(X.shape[0]))
    for row in range(groups.size):
        groups[Item(row)] = Int64(row % 6)
    emit("fa_grouped", cross_val_score(fa, X, cv=GroupKFold(3), groups=groups.copy()))
    emit("pca_stratified", cross_val_score(
        model, X, cv=StratifiedKFold(3), split_target=groups.copy(),
    ))
    assert_false(fa.__sklearn_is_fitted__())
    assert_equal(model.score(X), previous_score)
    with assert_raises(contains="groups are required"):
        _ = cross_val_score(fa, X, cv=GroupKFold(3), error_score=ErrorPolicy(False, 0))
    with assert_raises(contains="n_components"):
        _ = cross_val_score(
            PCA[dtype](X.shape[1] + 1, svd_solver="full"), X, cv=KFold(3),
            error_score=ErrorPolicy(True, 0),
        )
    var lda = LatentDirichletAllocation[dtype](n_components=2, random_state=0, max_iter=3)
    emit("lda", cross_val_score(lda, X, cv=3))
    emit("lda_perplexity_default", cross_val_score(lda, X, scoring=lda_perplexity_score[dtype]))
    emit("lda_perplexity_explicit", cross_val_score(
        lda, X, cv=reordered, scoring=lda_perplexity_score[dtype],
    ))
    emit("lda_perplexity_shuffled", cross_val_score(
        lda, X, cv=KFold(4, shuffle=True, random_state=42),
        scoring=lda_perplexity_score[dtype],
    ))
    assert_false(lda.__sklearn_is_fitted__())
    with assert_raises(contains="test scorer failed"):
        _ = cross_val_score(
            lda, X, cv=3, scoring=failing_lda_score[dtype],
            error_score=ErrorPolicy(True, 0),
        )
    var fallback = cross_val_score(
        lda, X, cv=3, scoring=failing_lda_score[dtype],
        error_score=ErrorPolicy(False, -123.0),
    )
    assert_equal(fallback.shape, Shape(3))
    for fold in range(fallback.size):
        assert_equal(fallback.item(fold), -123.0)

    var detailed = cross_validate(
        model, X, cv=reordered, return_estimator=True, return_indices=True,
    )
    assert_equal(detailed.estimators.value()[0].n_samples_, X.shape[0] - folds[3].test.size)
    assert_equal(detailed.indices.value()[0].test.item(0), folds[3].test.item(0))
    emit("pca_validate_explicit", detailed.scores.test_scores)
    assert_equal(model.score(X), previous_score)

    var perplexity = cross_validate(
        lda, X, cv=GroupKFold(3), groups=groups.copy(),
        scoring=lda_perplexity_score[dtype], return_train_score=True,
        return_estimator=True, return_indices=True, error_score=ErrorPolicy(True, 0),
    )
    assert_equal(perplexity.scores.test_scores.shape, Shape(1, 3, 1))
    assert_equal(perplexity.scores.train_scores.value().shape, Shape(1, 3, 1))
    assert_equal(len(perplexity.status), 3)
    assert_equal(len(perplexity.estimators.value()), 3)
    assert_equal(len(perplexity.indices.value()), 3)
    emit("lda_validate_test", perplexity.scores.test_scores)
    emit("lda_validate_train", perplexity.scores.train_scores.value())
    for fold in range(3):
        assert_false(perplexity.status[fold].failed)
        ref fitted = perplexity.estimators.value()[fold]
        assert_true(fitted.__sklearn_is_fitted__())
        emit("lda_validate_components", fitted.components_.value())
        emit("lda_validate_train_" + String(fold), perplexity.indices.value()[fold].train)
        emit("lda_validate_test_" + String(fold), perplexity.indices.value()[fold].test)
    assert_false(lda.__sklearn_is_fitted__())

    var failed = cross_validate(
        lda, X, cv=3, scoring=failing_lda_score[dtype], return_train_score=True,
        error_score=ErrorPolicy(False, -123.0),
    )
    for fold in range(3):
        assert_equal(failed.scores.test_scores.item(0, fold, 0), -123.0)
        assert_equal(failed.scores.train_scores.value().item(0, fold, 0), -123.0)
        assert_false(failed.status[fold].failed)

    emit("kde", cross_val_score(KernelDensity[dtype](bandwidth=1.3), X))

    with assert_raises(contains="rank-two"):
        _ = cross_val_score(model, zeros[dtype](Shape(9)))
    with assert_raises(contains="at least one split"):
        _ = cross_val_score(model, X, cv=List[IndexSplit]())
    with assert_raises(contains="all cross-validation fits failed"):
        _ = cross_val_score(PCA[dtype](X.shape[1] + 1, svd_solver="full"), X)
    with assert_raises(contains="n_components"):
        _ = cross_val_score(
            PCA[dtype](X.shape[1] + 1, svd_solver="full"), X, error_score=ErrorPolicy(True, 0),
        )
    evaluate_search(X)
    evaluate_pipeline_search(X)


def main() raises:
    var args = argv()
    if args[1] == "f32":
        evaluate(read_matrix[DType.float32](String(args[2])))
    else:
        evaluate(read_matrix[DType.float64](String(args[2])))
