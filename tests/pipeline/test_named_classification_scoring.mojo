from moxie.base import clone
from moxie.metrics import ClassificationScorer
from moxie.model_selection import (
    DenseSupervisedAdapter, DiscreteDistribution, ErrorPolicy, GridSearchCV, ParameterDomain,
    ParameterGrid, PrecisionMacro, RandomizedSearchCV, SearchRefit, SearchResults,
    StratifiedKFold, cross_val_score, cross_validate,
)
from moxie.svm import SVC
from moxie.pipeline import Pipeline
from moxie.preprocessing import StandardScaler
from numojo import Item, NDArray, Shape, array
from std.testing import assert_equal, assert_false, assert_raises, assert_true

comptime Dense = NDArray[DType.float64]
comptime Model = Pipeline[StandardScaler[], SVC[]]
comptime Labels = List[Float64]
comptime Scorer = PrecisionMacro[Model, Dense, Labels]
comptime Adapter = DenseSupervisedAdapter[Model, Labels, S=Scorer]
comptime NamedAdapter = DenseSupervisedAdapter[Model, Labels, S=ClassificationScorer[Model]]


def configure(mut model: Model, params: Dict[String, Float64]) raises:
    var config = model.get_params()
    config.estimator.C = params["C"]
    _ = model.set_params(config)


def check_named_validation(
    model: Model, X: Dense, y: Labels, weights: Dense, split_target: NDArray[DType.int64],
) raises:
    var adapter = NamedAdapter(classifier=True)
    var metric = "precision_macro"
    var folds = adapter.default_cv(X, y)
    var fit_weights = Dense(Shape(weights.size))
    for row in range(weights.size):
        fit_weights[Item(row)] = Float64(row % 4 + 1)
    var defaults = cross_validate[NamedAdapter](
        model, X, y, adapter, scoring=metric,
        return_train_score=True, return_estimator=True, return_indices=True,
        error_score=ErrorPolicy(True, 0),
    )
    var explicit = cross_validate[NamedAdapter](
        model, X, y, adapter, scoring=metric, cv=adapter.default_cv(X, y),
        fit_metadata=fit_weights.copy(), score_metadata=weights.copy(), return_train_score=True,
    )
    var splitter = cross_validate[NamedAdapter](
        model, X, y, adapter, scoring=metric, cv=StratifiedKFold(5),
        split_target=split_target.copy(),
    )
    var weighted_splitter = cross_validate[NamedAdapter](
        model, X, y, adapter, scoring=metric, cv=StratifiedKFold(5),
        split_target=split_target.copy(), fit_metadata=fit_weights^, score_metadata=weights.copy(),
    )
    assert_equal(len(defaults.scores.metric_names), 1)
    assert_equal(defaults.scores.metric_names[0], "score")
    assert_equal(len(defaults.estimators.value()), len(folds))
    assert_equal(len(defaults.indices.value()), len(folds))
    assert_false(Bool(splitter.scores.train_scores))
    assert_false(Bool(splitter.estimators))
    assert_false(Bool(splitter.indices))
    for fold in range(len(folds)):
        var index = Item(0, fold, 0)
        assert_true(defaults.estimators.value()[fold].__sklearn_is_fitted__())
        ref returned = defaults.indices.value()[fold]
        assert_equal(returned.train.size, folds[fold].train.size)
        assert_equal(returned.test.size, folds[fold].test.size)
        for row in range(returned.train.size):
            assert_equal(returned.train[Item(row)], folds[fold].train[Item(row)])
        for row in range(returned.test.size):
            assert_equal(returned.test[Item(row)], folds[fold].test[Item(row)])
        assert_equal(defaults.scores.test_scores[index], splitter.scores.test_scores[index])
        assert_equal(explicit.scores.test_scores[index], weighted_splitter.scores.test_scores[index])
        print("validate_test", defaults.scores.test_scores[index])
        print("validate_train", defaults.scores.train_scores.value()[index])
        print("validate_weighted_test", explicit.scores.test_scores[index])
        print("validate_weighted_train", explicit.scores.train_scores.value()[index])
    assert_false(model.__sklearn_is_fitted__())
    with assert_raises(contains="unknown scorer 'missing'"):
        _ = cross_validate[NamedAdapter](
            model, X, y, adapter, scoring="missing", cv=StratifiedKFold(31),
        )


def check_named_multimetric_validation(
    model: Model, X: Dense, y: Labels, weights: Dense, split_target: NDArray[DType.int64],
) raises:
    var adapter = NamedAdapter(classifier=True)
    var metrics: List[String] = ["recall_macro", "accuracy", "precision_macro"]
    var folds = adapter.default_cv(X, y)
    var n_folds = len(folds)
    var fit_weights = Dense(Shape(weights.size))
    for row in range(weights.size):
        fit_weights[Item(row)] = Float64(row % 4 + 1)
    var defaults = cross_validate[NamedAdapter](
        model, X, y, adapter, scoring=metrics,
        return_train_score=True, return_estimator=True, return_indices=True,
        error_score=ErrorPolicy(True, 0),
    )
    var explicit = cross_validate[NamedAdapter](
        model, X, y, adapter, scoring=metrics, cv=folds^,
        fit_metadata=fit_weights.copy(), score_metadata=weights.copy(), return_train_score=True,
    )
    var splitter = cross_validate[NamedAdapter](
        model, X, y, adapter, scoring=metrics, cv=StratifiedKFold(5),
        split_target=split_target.copy(),
    )
    var weighted_splitter = cross_validate[NamedAdapter](
        model, X, y, adapter, scoring=metrics, cv=StratifiedKFold(5),
        split_target=split_target.copy(), fit_metadata=fit_weights^, score_metadata=weights.copy(),
    )
    assert_equal(defaults.scores.metric_names, metrics)
    assert_equal(explicit.scores.metric_names, metrics)
    assert_equal(splitter.scores.metric_names, metrics)
    assert_equal(weighted_splitter.scores.metric_names, metrics)
    assert_equal(defaults.scores.test_scores.shape, Shape(1, n_folds, len(metrics)))
    assert_equal(defaults.scores.train_scores.value().shape, defaults.scores.test_scores.shape)
    assert_equal(len(defaults.estimators.value()), n_folds)
    assert_equal(len(defaults.indices.value()), n_folds)
    assert_false(Bool(splitter.scores.train_scores))
    for fold in range(n_folds):
        assert_true(defaults.estimators.value()[fold].__sklearn_is_fitted__())
        for metric in range(len(metrics)):
            var index = Item(0, fold, metric)
            assert_equal(defaults.scores.test_scores[index], splitter.scores.test_scores[index])
            assert_equal(explicit.scores.test_scores[index], weighted_splitter.scores.test_scores[index])
            print("multi_test_" + metrics[metric], defaults.scores.test_scores[index])
            print("multi_train_" + metrics[metric], defaults.scores.train_scores.value()[index])
            print("multi_weighted_test_" + metrics[metric], explicit.scores.test_scores[index])
            print("multi_weighted_train_" + metrics[metric], explicit.scores.train_scores.value()[index])
    assert_false(model.__sklearn_is_fitted__())

    var singleton = cross_validate[NamedAdapter](model, X, y, adapter, scoring=["accuracy"])
    assert_equal(singleton.scores.metric_names, List[String](["accuracy"]))
    with assert_raises(contains="scoring names must be nonempty"):
        _ = cross_validate[NamedAdapter](model, X, y, adapter, scoring=List[String]())
    with assert_raises(contains="duplicate metric name 'recall_macro'"):
        _ = cross_validate[NamedAdapter](model, X, y, adapter, scoring=["recall_macro", "recall_macro"])
    with assert_raises(contains="unknown scorer 'missing'"):
        _ = cross_validate[NamedAdapter](
            model, X, y, adapter, scoring=["accuracy", "missing"], cv=StratifiedKFold(31),
        )


def emit_named_search(prefix: String, results: SearchResults[Float64]) raises:
    ref names = results.scores.metric_names
    ref train = results.scores.train_scores.value()
    for candidate in range(len(results.params)):
        print(prefix + "_C", results.params[candidate]["C"])
        for metric in range(len(names)):
            var label = prefix + "_" + names[metric]
            print(label + "_mean", results.mean_test_score[Item(candidate, metric)])
            print(label + "_rank", results.rank_test_score[Item(candidate, metric)])
            for fold in range(results.scores.test_scores.shape[1]):
                print(label + "_test", results.scores.test_scores[Item(candidate, fold, metric)])
                print(label + "_train", train[Item(candidate, fold, metric)])


def check_named_search(model: Model, X: Dense, y: Labels, weights: Dense, split_target: NDArray[DType.int64]) raises:
    comptime Grid = GridSearchCV[NamedAdapter]
    comptime SplitGrid = GridSearchCV[NamedAdapter, SearchRefit[Float64], StratifiedKFold]
    comptime Random = RandomizedSearchCV[NamedAdapter]
    var adapter = NamedAdapter(configure, classifier=True)
    var candidates: Dict[String, List[Float64]] = {"C": [0.1, 1.0, 10.0]}
    var grids: List[Dict[String, List[Float64]]] = [candidates.copy()]
    var grid = ParameterGrid[Float64](candidates)
    var domains: List[List[ParameterDomain[DiscreteDistribution[Float64]]]] = [[ParameterDomain[DiscreteDistribution[Float64]]("C", candidates["C"])]]
    var names: List[String] = ["recall_macro", "precision_macro"]
    var scalar = Grid(model, candidates, adapter, scoring="precision_macro", return_train_score=True)
    _ = scalar.fit(X, y)
    assert_false(scalar.multimetric_())
    assert_equal(scalar.cv_results_().scores.metric_names[0], "score")
    emit_named_search("grid_string", scalar.cv_results_())
    print("grid_string_best", scalar.best_index_())
    print("grid_string_score", scalar.score(X, y))

    var multi = SplitGrid(
        model, grids, adapter, scoring=names, cv=StratifiedKFold(5),
        refit="precision_macro", return_train_score=True,
    )
    assert_false(multi.__sklearn_is_fitted__())
    var fit_weights = Dense(Shape(weights.size))
    for row in range(weights.size):
        fit_weights[Item(row)] = Float64(row % 4 + 1)
    _ = multi.fit(X, y, fit_weights.copy(), weights.copy(), groups=None, split_target=split_target.copy())
    assert_true(multi.multimetric_())
    var results = multi.cv_results_()
    assert_equal(results.scores.metric_names[0], names[0])
    assert_equal(results.scores.metric_names[1], names[1])
    emit_named_search("grid_list", results)
    print("grid_list_best", multi.best_index_())
    print("grid_list_score", multi.score(X, y, metadata=weights.copy()))
    var cloned = clone(multi)
    assert_false(cloned.__sklearn_is_fitted__())
    _ = cloned.fit(X, y, fit_weights.copy(), weights.copy(), groups=None, split_target=split_target.copy())
    assert_equal(cloned.best_score_(), multi.best_score_())

    var sampled = Random(
        model, grid, adapter, scoring=names, refit="precision_macro", cv=adapter.default_cv(X, y),
        n_iter=2, random_state=7, return_train_score=True,
    )
    _ = sampled.fit(X, y)
    assert_true(sampled.multimetric_())
    emit_named_search("random_list", sampled.cv_results_())
    print("random_list_best", sampled.best_index_())
    print("random_list_score", sampled.score(X, y))

    var sampled_single = Random(
        model, domains, adapter, scoring="precision_macro",
        n_iter=2, random_state=7, return_train_score=True,
    )
    _ = sampled_single.fit(X, y)
    assert_false(sampled_single.multimetric_())
    emit_named_search("random_string", sampled_single.cv_results_())
    print("random_string_best", sampled_single.best_index_())
    print("random_string_score", sampled_single.score(X, y))

    var singleton = Grid(model, grid, adapter, scoring=["accuracy"], refit=False)
    _ = singleton.fit(X, y)
    assert_true(singleton.multimetric_())
    assert_equal(singleton.cv_results_().scores.metric_names[0], "accuracy")
    with assert_raises(contains="AttributeError: best_score_"):
        _ = singleton.best_score_()
    with assert_raises(contains="multimetric refit requires a metric name"):
        var invalid_refit = Grid(model, candidates, adapter, scoring=["accuracy"])
        _ = invalid_refit.fit(X, y)
    with assert_raises(contains="unknown scorer 'missing'"):
        _ = Grid(model, grids, adapter, scoring="missing")
    with assert_raises(contains="duplicate metric name 'accuracy'"):
        _ = Random(model, domains, adapter, scoring=["accuracy", "accuracy"])
    with assert_raises(contains="scoring names must be nonempty"):
        _ = Grid(model, grid, adapter, scoring=List[String]())
    with assert_raises(contains="unknown scorer 'missing'"):
        _ = Random(model, grid, adapter, scoring=["accuracy", "missing"])

def main() raises:
    var X = Dense(Shape(30, 2))
    var y = Labels()
    var codes = List[Int64]()
    var weights = Dense(Shape(30))
    for row in range(30):
        X[Item(row, 0)] = Float64(row % 3) + Float64(row) / 10.0
        X[Item(row, 1)] = Float64((row * 7) % 5)
        y.append(Float64(row % 3))
        codes.append(Int64(row % 3))
        weights[Item(row)] = Float64(row % 7 + 1)
    var model = Pipeline(StandardScaler(), SVC())
    var adapter = Adapter(configure, classifier=True, scoring=Scorer())
    var scores = cross_val_score[Adapter](
        model, X, y, adapter, fit_metadata=None, score_metadata=weights.copy(),
    )
    assert_equal(scores.size, 5)
    for fold in range(scores.size):
        print("weighted_cv", scores[Item(fold)])

    check_named_validation(model, X, y, weights, array[DType.int64](codes, [30]))
    check_named_multimetric_validation(model, X, y, weights, array[DType.int64](codes, [30]))

    var named = NamedAdapter(classifier=True)
    var metric = "precision_macro"
    var named_scores = cross_val_score[NamedAdapter](
        model, X, y, named, scoring=metric, fit_metadata=None, score_metadata=weights.copy(),
    )
    var splitter_scores = cross_val_score[NamedAdapter](
        model, X, y, named, scoring=metric, cv=StratifiedKFold(5),
        split_target=array[DType.int64](codes, [30]),
    )
    var weighted_splitter_scores = cross_val_score[NamedAdapter](
        model, X, y, named, scoring=metric, cv=StratifiedKFold(5),
        split_target=array[DType.int64](codes, [30]),
        fit_metadata=None, score_metadata=weights.copy(),
    )
    var explicit_scores = cross_val_score[NamedAdapter](
        model, X, y, named, scoring=metric, cv=named.default_cv(X, y),
    )
    assert_equal(named_scores.size, scores.size)
    assert_equal(splitter_scores.size, scores.size)
    assert_equal(weighted_splitter_scores.size, scores.size)
    assert_equal(explicit_scores.size, scores.size)
    for fold in range(scores.size):
        assert_equal(named_scores[Item(fold)], scores[Item(fold)])
        assert_equal(weighted_splitter_scores[Item(fold)], scores[Item(fold)])
        assert_equal(explicit_scores[Item(fold)], splitter_scores[Item(fold)])
        print("named_weighted_cv", named_scores[Item(fold)])
        print("named_splitter_cv", splitter_scores[Item(fold)])
    with assert_raises(contains="unknown scorer 'missing'"):
        _ = cross_val_score[NamedAdapter](model, X, y, named, scoring="missing")

    var grid: Dict[String, List[Float64]] = {"C": [0.1, 1.0, 10.0]}
    var search = GridSearchCV[Adapter](model, grid, adapter)
    with assert_raises(contains="NotFittedError"):
        _ = search.best_score_()
    _ = search.fit(X, y)
    assert_equal(search.n_splits_(), 5)
    var results = search.cv_results_()
    for candidate in range(len(results.params)):
        for fold in range(search.n_splits_()):
            print("search_fold", results.scores.test_scores[Item(candidate, fold, 0)])
    print("best_index", search.best_index_())
    print("best_score", search.best_score_())
    print("refit_score", search.score(X, y))
    assert_false(model.__sklearn_is_fitted__())
    assert_false(clone(search).__sklearn_is_fitted__())
    check_named_search(model, X, y, weights, array[DType.int64](codes, [30]))
