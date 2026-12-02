"""Isotonic CV/search parity fixtures from the pinned sklearn isotonic module."""

from moxie.isotonic import IsotonicCVAdapter, IsotonicRegression, IsotonicSearchValue
from moxie.model_selection import (
    ErrorPolicy,
    GridSearchCV,
    GroupKFold,
    ParameterGrid,
    RandomizedSearchCV,
    KFold,
    cross_val_predict,
    cross_val_score,
    cross_validate,
)
from numojo import NDArray, NDArrayStrides, Shape, array, zeros
from std.math import abs
from std.testing import assert_equal, assert_false, assert_raises, assert_true


def assert_scores(actual: NDArray[DType.float64], expected: List[Float64], atol: Float64) raises:
    var scores = actual.tolist()
    assert_equal(len(scores), len(expected))
    for i in range(len(expected)):
        assert_true(abs(scores[i] - expected[i]) <= atol)


def test_search[dtype: DType, list_inputs: Bool](
    X: IsotonicCVAdapter[dtype, list_inputs].Scorer.Input,
    y: IsotonicCVAdapter[dtype, list_inputs].Scorer.Target,
    var fit_weights: IsotonicCVAdapter[dtype, list_inputs].Scorer.Metadata,
    var score_weights: IsotonicCVAdapter[dtype, list_inputs].Scorer.Metadata,
) raises:
    comptime Adapter = IsotonicCVAdapter[dtype, list_inputs]
    var model = IsotonicRegression[dtype](out_of_bounds="clip")
    var adapter = Adapter()
    var scorer = adapter.default_scorer()
    var folds = adapter.default_cv(X, y)
    assert_equal(len(folds), 5)
    var scores = cross_val_score[Adapter](
        model, X, y, adapter, scorer.copy(), folds, None, None,
    )
    var weighted = cross_val_score[Adapter](
        model, X, y, adapter, scorer^, folds, fit_weights, score_weights,
    )
    comptime if dtype == DType.float64:
        assert_scores(
            scores, [0, 0.20987654320987637, 0.20987654320987692, 0.20987654320987692, 0], 2e-12,
        )
        assert_scores(
            weighted,
            [-0.8, -0.053497942386831365, 0.08578664134219727,
             -0.2345679012345674, -0.7401315789473684],
            2e-12,
        )
    else:
        assert_scores(
            scores, [0, 0.20987647771835327, 0.2098766565322876, 0.2098766565322876, 0], 2e-6,
        )
        assert_scores(
            weighted,
            [-0.8000000715255737, -0.053498029708862305, 0.08578681945800781,
             -0.23456799983978271, -0.7401316165924072],
            2e-6,
        )
    assert_false(model.__sklearn_is_fitted__())

    var grid = Dict[String, List[IsotonicSearchValue]]()
    grid["y_max"] = [
        IsotonicSearchValue(4.0),
        IsotonicSearchValue(8.0),
        IsotonicSearchValue(NoneType()),
    ]
    var search = GridSearchCV[Adapter](model, grid, adapter)
    _ = search.fit(X, y)
    var results = search.cv_results_()
    ref means = results.mean_test_score
    assert_equal(means.shape[0], 3)
    assert_equal(means.shape[1], 1)
    comptime if dtype == DType.float64:
        assert_scores(means, [-3.7358024691358027, 0.12592592592592605, 0.12592592592592605], 2e-12)
    else:
        assert_scores(means, [-3.735802471637726, 0.1259259581565857, 0.1259259581565857], 2e-6)
    assert_equal(search.best_index_(), 1)
    var best = search.best_params_()
    assert_equal(best["y_max"][Float64], 8.0)
    var expected: List[Scalar[dtype]] = [0, 1.5, 1.5, 3.5, 3.5, 5.5, 5.5, 7.5, 7.5, 8]
    assert_equal(search.predict(X).tolist(), expected)
    assert_equal(search.transform(X).tolist(), expected)
    assert_false(model.__sklearn_is_fitted__())


def test_metadata_length[list_inputs: Bool](
    X: IsotonicCVAdapter[DType.float64, list_inputs].Scorer.Input,
    y: IsotonicCVAdapter[DType.float64, list_inputs].Scorer.Target,
    oversized: IsotonicCVAdapter[DType.float64, list_inputs].Scorer.Metadata,
    undersized: IsotonicCVAdapter[DType.float64, list_inputs].Scorer.Metadata,
) raises:
    comptime Adapter = IsotonicCVAdapter[DType.float64, list_inputs]
    var adapter = Adapter()
    var model = IsotonicRegression(out_of_bounds="clip")
    var grid = Dict[String, List[IsotonicSearchValue]]()
    grid["y_max"] = [IsotonicSearchValue(4.0)]
    var search = GridSearchCV[Adapter](model, grid, adapter)
    for weights in [oversized.copy(), undersized.copy()]:
        with assert_raises(contains="one value per sample"):
            _ = cross_val_score[Adapter](
                model, X, y, adapter, fit_metadata=weights, score_metadata=None,
            )
        with assert_raises(contains="one value per sample"):
            _ = cross_val_score[Adapter](
                model, X, y, adapter, fit_metadata=None, score_metadata=weights,
            )
        with assert_raises(contains="one value per sample"):
            _ = search.fit(X, y, weights, None)
        with assert_raises(contains="one value per sample"):
            _ = search.fit(X, y, None, weights)


def test_validation() raises:
    comptime Adapter = IsotonicCVAdapter[]
    var adapter = IsotonicCVAdapter()
    var X = zeros[DType.float64](Shape(5, 1))
    var y = zeros[DType.float64](Shape(5))
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: [5, 6]"):
        _ = adapter.default_cv(X, zeros[DType.float64](Shape(6)))
    with assert_raises(contains="1 feature"):
        _ = adapter.default_cv(zeros[DType.float64](Shape(5, 2)), y)
    with assert_raises(contains="y should be a 1d array"):
        _ = adapter.default_cv(X, X)
    var folds = adapter.default_cv(X, y)
    with assert_raises(contains="sample_weight should be a 1d array"):
        _ = adapter.metadata_rows(X.copy(), folds[0].train)
    with assert_raises(contains="sample_weight should be a 1d array"):
        _ = cross_val_score[IsotonicCVAdapter[]](
            IsotonicRegression(), X, y, adapter, fit_metadata=None, score_metadata=X.copy(),
        )
    with assert_raises(contains="sample index out of bounds"):
        _ = adapter.metadata_rows(zeros[DType.float64](Shape(1)), folds[0].train)

    var names: List[String] = ["r2", "neg_mean_absolute_error"]
    var results = cross_validate[Adapter](
        IsotonicRegression(), zeros[DType.float64](Shape(10, 1)),
        zeros[DType.float64](Shape(10)), adapter, scoring=names.copy(),
    )
    assert_equal(results.scores.metric_names, names)
    assert_equal(
        results.scores.test_scores.tolist(),
        [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
    )
    with assert_raises(contains="unknown scorer"):
        _ = cross_val_score[Adapter](IsotonicRegression(), X, y, adapter, scoring="unknown")

    var model = IsotonicRegression(y_min=0.0, y_max=1.0)
    var params = Dict[String, IsotonicSearchValue]()
    params["y_min"] = IsotonicSearchValue(NoneType())
    params["increasing"] = IsotonicSearchValue(False)
    params["out_of_bounds"] = IsotonicSearchValue(String("clip"))
    adapter.configure(model, params)
    assert_false(Bool(model.y_min))
    assert_true(model.y_max == Optional[Float64](1.0))
    assert_false(model.increasing[Bool])
    assert_equal(model.out_of_bounds, "clip")
    params["increasing"] = IsotonicSearchValue(String("auto"))
    adapter.configure(model, params)
    assert_equal(model.increasing[String], "auto")
    params["y_min"] = IsotonicSearchValue(1.0)
    params["y_max"] = IsotonicSearchValue(True)
    with assert_raises(contains="y_max requires Float64 or None"):
        adapter.configure(model, params)
    assert_false(Bool(model.y_min))
    params["y_max"] = IsotonicSearchValue(NoneType())
    params["unknown"] = IsotonicSearchValue(0.0)
    with assert_raises(contains="invalid isotonic parameter unknown"):
        adapter.configure(model, params)
    assert_true(model.y_max == Optional[Float64](1.0))


def test_prediction_validation() raises:
    comptime Adapter = IsotonicCVAdapter[]
    var adapter = Adapter()
    var model = IsotonicRegression(out_of_bounds="clip")
    var X = array([0.0, 1.0, 2.0, 3.0, 4.0], [5, 1])
    var y = array([0.0, 2.0, 4.0, 6.0, 8.0], [5])
    _ = model.fit(X, y)
    var predicted = cross_val_predict[Adapter](model, X, y, adapter)
    assert_equal(predicted.tolist(), [2.0, 2.0, 4.0, 6.0, 6.0])
    assert_equal(model.predict(X).tolist(), y.tolist())

    var folds = adapter.default_cv(X, y)
    _ = folds.pop()
    with assert_raises(contains="test indices to partition samples"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, folds, None)
    with assert_raises(contains="supports method='predict' only"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, method="predict_proba")
    with assert_raises(contains="one value per sample"):
        _ = cross_val_predict[Adapter](
            model, X, y, adapter, cv=KFold(), fit_metadata=array([1.0], [1]),
        )


def test_named_metadata() raises:
    comptime Adapter = IsotonicCVAdapter[DType.float64, list_inputs=True]
    var adapter = Adapter()
    var model = IsotonicRegression(out_of_bounds="clip")
    var metadata = Dict[String, List[Float64]]()
    var empty = adapter.route_metadata(model, metadata)
    assert_false(Bool(empty.fit))
    assert_false(Bool(empty.score))

    metadata["sample_weight"] = [1, 2]
    _ = model.set_fit_request(sample_weight=True)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = adapter.route_metadata(model, metadata)
    _ = model.set_score_request(sample_weight=False)
    var fit_only = adapter.route_metadata(model, metadata)
    assert_equal(fit_only.fit.value(), metadata["sample_weight"])
    assert_false(Bool(fit_only.score))

    _ = model.set_fit_request(sample_weight=False).set_score_request(sample_weight=True)
    var score_only = adapter.route_metadata(model, metadata)
    assert_false(Bool(score_only.fit))
    assert_equal(score_only.score.value(), metadata["sample_weight"])

    metadata["typo"] = [3, 4]
    with assert_raises(contains="unexpected metadata typo"):
        _ = adapter.route_metadata(model, metadata)
    metadata = Dict[String, List[Float64]]()
    metadata["sample_weight"] = [1, 2]
    _ = model.set_score_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata sample_weight"):
        _ = adapter.route_metadata(model, metadata)
    assert_false(model.__sklearn_is_fitted__())


def test_explicit_scorer_metadata() raises:
    comptime Adapter = IsotonicCVAdapter[DType.float64, list_inputs=True]
    var adapter = Adapter()
    var model = IsotonicRegression()
    _ = model.set_fit_request(sample_weight=True).set_score_request(sample_weight="unused")
    var scorer = Adapter.Scorer("neg_mean_absolute_error")
    var metadata = Dict[String, List[Float64]]()
    metadata["sample_weight"] = [1, 2]
    var fit_only = adapter.route_metadata(model, metadata, scoring=scorer)
    assert_equal(fit_only.fit.value(), [1, 2])
    assert_false(Bool(fit_only.score))

    _ = scorer.set_score_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = adapter.route_metadata(model, metadata, scoring=scorer)
    _ = scorer.set_score_request(sample_weight=False)
    assert_false(Bool(adapter.route_metadata(model, metadata, scoring=scorer).score))

    _ = scorer.set_score_request(sample_weight="validation")
    metadata["validation"] = [4, 3]
    var routed = adapter.route_metadata(model, metadata, scoring=scorer)
    assert_equal(routed.fit.value(), [1, 2])
    assert_equal(routed.score.value(), [4, 3])
    metadata["validation"][0] = 0
    assert_equal(routed.score.value(), [4, 3])
    metadata["unused"] = [1, 1]
    with assert_raises(contains="unexpected metadata unused"):
        _ = adapter.route_metadata(model, metadata, scoring=scorer)


def test_prediction_metadata() raises:
    var adapter = IsotonicCVAdapter[DType.float64, list_inputs=True]()
    var model = IsotonicRegression()
    var metadata = Dict[String, List[Float64]]()
    assert_false(Bool(adapter.route_fit_metadata(model, metadata)))
    metadata["sample_weight"] = [1, 2]
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = adapter.route_fit_metadata(model, metadata)
    _ = model.set_fit_request(sample_weight=True)
    var routed = adapter.route_fit_metadata(model, metadata)
    metadata["sample_weight"][0] = 3
    assert_equal(routed.value(), [1.0, 2.0])

    _ = model.set_fit_request(sample_weight=False).set_score_request(sample_weight=True)
    with assert_raises(contains="unexpected metadata sample_weight"):
        _ = adapter.route_fit_metadata(model, metadata)

    metadata = Dict[String, List[Float64]]()
    metadata["scoring"] = [1, 2]
    _ = model.set_fit_request(sample_weight="training").set_score_request(sample_weight="scoring")
    with assert_raises(contains="unexpected metadata scoring"):
        _ = adapter.route_fit_metadata(model, metadata)


def test_named_prediction_entry_point() raises:
    comptime Adapter = IsotonicCVAdapter[]
    var adapter = Adapter()
    var model = IsotonicRegression(out_of_bounds="clip")
    var X = array([0.0, 1.0, 2.0, 3.0, 4.0], [5, 1])
    var y = array([0.0, 2.0, 4.0, 6.0, 8.0], [5])
    _ = model.fit(X, y)
    var metadata = Dict[String, NDArray[DType.float64]]()
    var predicted = cross_val_predict[Adapter](model, X, y, adapter, metadata=metadata)
    assert_equal(predicted.tolist(), [2.0, 2.0, 4.0, 6.0, 6.0])

    metadata["sample_weight"] = array([1.0], [1])
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, metadata=metadata)
    _ = model.set_fit_request(sample_weight=True)
    with assert_raises(contains="one value per sample"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, cv=KFold(), metadata=metadata)
    _ = model.set_fit_request(sample_weight=False).set_score_request(sample_weight=True)
    with assert_raises(contains="unexpected metadata sample_weight"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, metadata=metadata)
    assert_equal(model.predict(X).tolist(), y.tolist())


def test_named_scoring_entry_point() raises:
    comptime Adapter = IsotonicCVAdapter[DType.float64, True]
    var adapter = Adapter()
    var model = IsotonicRegression(out_of_bounds="clip")
    var X: List[Float64] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    var y: List[Float64] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 9]
    var metadata = Dict[String, List[Float64]]()
    var empty = cross_val_score[Adapter](model, X, y, adapter, metadata=metadata)
    assert_equal(empty.tolist(), cross_val_score[Adapter](model, X, y, adapter).tolist())
    var unweighted = cross_validate[Adapter](model, X, y, adapter, metadata=metadata)
    assert_equal(unweighted.scores.test_scores.tolist(), empty.tolist())
    assert_false(Bool(unweighted.scores.train_scores))
    assert_false(Bool(unweighted.estimators))
    assert_false(Bool(unweighted.indices))

    metadata["sample_weight"] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = cross_val_score[Adapter](model, X, y, adapter, metadata=metadata)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = cross_validate[Adapter](model, X, y, adapter, metadata=metadata)
    _ = model.set_fit_request(sample_weight=True).set_score_request(sample_weight=False)
    var weighted = cross_val_score[Adapter](
        model, X, y, adapter, cv=adapter.default_cv(X, y), metadata=metadata,
    )
    var direct = cross_val_score[Adapter](
        model, X, y, adapter,
        fit_metadata=metadata["sample_weight"].copy(), score_metadata=None,
    )
    assert_equal(weighted.tolist(), direct.tolist())
    var validated = cross_validate[Adapter](
        model, X, y, adapter, cv=adapter.default_cv(X, y), metadata=metadata,
        return_estimator=True, return_indices=True,
    )
    assert_equal(validated.scores.test_scores.tolist(), direct.tolist())
    assert_equal(validated.scores.metric_names, ["score"])
    var expected_folds = adapter.default_cv(X, y)
    assert_equal(len(validated.estimators.value()), len(expected_folds))
    assert_equal(len(validated.indices.value()), len(expected_folds))
    for i in range(len(expected_folds)):
        assert_true(validated.estimators.value()[i].__sklearn_is_fitted__())
        assert_equal(validated.indices.value()[i].test.tolist(), expected_folds[i].test.tolist())

    _ = model.set_score_request(sample_weight=True)
    var scorer = Adapter.Scorer("neg_mean_absolute_error")
    var named_scores = cross_val_score[Adapter](
        model, X, y, adapter, scoring="neg_mean_absolute_error", metadata=metadata,
        cv=adapter.default_cv(X, y),
    )
    var named_validation = cross_validate[Adapter](
        model, X, y, adapter, scoring="neg_mean_absolute_error", metadata=metadata, cv=KFold(),
        return_estimator=True, return_indices=True,
    )
    assert_equal(named_validation.scores.test_scores.tolist(), named_scores.tolist())
    assert_equal(named_validation.scores.metric_names, ["score"])
    assert_equal(len(named_validation.estimators.value()), len(expected_folds))
    assert_equal(len(named_validation.indices.value()), len(expected_folds))
    _ = scorer.set_score_request(sample_weight="scoring")
    _ = model.set_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata sample_weight"):
        _ = cross_val_score[Adapter](model, X, y, adapter, scoring="r2", metadata=metadata)
    with assert_raises(contains="unexpected metadata sample_weight"):
        _ = cross_validate[Adapter](model, X, y, adapter, scoring="r2", metadata=metadata)
    with assert_raises(contains="unexpected metadata sample_weight"):
        _ = cross_val_score[Adapter](
            model, X, y, adapter, scoring=scorer.copy(), metadata=metadata,
        )
    with assert_raises(contains="unexpected metadata sample_weight"):
        _ = cross_validate[Adapter](
            model, X, y, adapter, scoring=scorer.copy(), metadata=metadata,
        )
    metadata = Dict[String, List[Float64]]()
    metadata["scoring"] = [1]
    with assert_raises(contains="one value per sample"):
        _ = cross_val_score[Adapter](
            model, X, y, adapter, cv=KFold(3), scoring=scorer.copy(), metadata=metadata,
            error_score=ErrorPolicy(False, -123.0),
        )
    with assert_raises(contains="one value per sample"):
        _ = cross_validate[Adapter](
            model, X, y, adapter, cv=KFold(3), scoring=scorer^, metadata=metadata,
            error_score=ErrorPolicy(False, -123.0),
        )
    assert_false(model.__sklearn_is_fitted__())


def test_multimetric_metadata_validation() raises:
    comptime Adapter = IsotonicCVAdapter[DType.float64, True]
    var model = IsotonicRegression(out_of_bounds="clip")
    _ = model.set_fit_request(sample_weight="training")
    var x: List[Float64] = [0, 1, 2, 3, 4, 5]
    var y: List[Float64] = [1, 0, 3, 2, 5, 4]
    var weights: List[Float64] = [1, 2, 3, 4, 5, 6]
    var metadata = {"training": weights.copy()}
    var names: List[String] = ["r2", "neg_mean_absolute_error"]

    var named = cross_validate[Adapter](
        model, x, y, Adapter(), scoring=names, cv=KFold(3), metadata=metadata,
        return_estimator=True, return_indices=True,
    )
    assert_equal(named.scores.metric_names, names)
    assert_equal(len(named.estimators.value()), 3)
    assert_equal(len(named.indices.value()), 3)

    var r2 = Adapter.Scorer("r2")
    _ = r2.set_score_request(sample_weight="scoring")
    var mae = Adapter.Scorer("neg_mean_absolute_error")
    _ = mae.set_score_request(sample_weight=None)
    var scorers: List[Adapter.Scorer] = [r2^, mae^]
    var short_weights: List[Float64] = [1.0]
    metadata["scoring"] = short_weights^
    with assert_raises(contains="one value per sample"):
        _ = cross_validate[Adapter](
            model, x, y, Adapter(), scorers, names, cv=KFold(3), metadata=metadata,
            error_score=ErrorPolicy(False, -123.0),
        )
    with assert_raises(contains="unexpected metadata scoring"):
        _ = cross_validate[Adapter](
            model, x, y, Adapter(), scoring=names, cv=KFold(3), metadata=metadata,
        )
    metadata["scoring"] = weights.copy()
    metadata["sample_weight"] = weights.copy()
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = cross_validate[Adapter](
            model, x, y, Adapter(), scorers, names, cv=KFold(3), metadata=metadata,
        )
    assert_false(model.__sklearn_is_fitted__())


def test_search_named_metadata() raises:
    comptime Adapter = IsotonicCVAdapter[DType.float64, True]
    comptime Grid = GridSearchCV[Adapter, CV=GroupKFold]
    comptime Random = RandomizedSearchCV[Adapter, CV=GroupKFold]
    var X: List[Float64] = [0, 1, 2, 3, 4, 5]
    var y: List[Float64] = [1, 0, 3, 2, 5, 4]
    var model = IsotonicRegression(out_of_bounds="clip")
    var adapter = Adapter()
    var grid = Dict[String, List[IsotonicSearchValue]]()
    grid["y_max"] = [IsotonicSearchValue(4.0), IsotonicSearchValue(6.0)]
    var weights: List[Float64] = [1, 2, 3, 4, 5, 6]
    var metadata = {"training": weights.copy()}
    var group_labels: List[Int64] = [0, 0, 1, 1, 2, 2]
    var groups = array(group_labels, [6])
    _ = model.set_fit_request(sample_weight="training").set_score_request(
        sample_weight="estimator_score",
    )

    var grid_search = Grid(model, grid, adapter, scoring="r2", cv=GroupKFold(3))
    var random_search = Random(
        model, ParameterGrid[IsotonicSearchValue](grid), adapter,
        scoring="r2", cv=GroupKFold(3), random_state=7, n_iter=2,
    )
    _ = grid_search.fit(X, y, metadata=metadata, groups=groups.copy())
    _ = random_search.fit(X, y, metadata=metadata, groups=groups.copy())
    assert_equal(grid_search.n_splits_(), 3)
    assert_equal(random_search.n_splits_(), 3)
    assert_equal(grid_search.best_index_(), random_search.best_index_())

    var empty = Dict[String, List[Float64]]()
    assert_equal(grid_search.score(X, y, metadata=empty),
                 grid_search.score(X, y, metadata=Optional[List[Float64]]()))
    assert_equal(random_search.score(X, y, metadata=empty),
                 random_search.score(X, y, metadata=Optional[List[Float64]]()))
    with assert_raises(contains="unexpected metadata training"):
        _ = grid_search.score(X, y, metadata=metadata)
    var estimator_weights = {"estimator_score": weights.copy()}
    with assert_raises(contains="unexpected metadata estimator_score"):
        _ = random_search.score(X, y, metadata=estimator_weights)

    var default_search = GridSearchCV[Adapter](model, grid, adapter)
    with assert_raises(contains="NotFittedError"):
        _ = default_search.score(X, y, metadata=estimator_weights)
    _ = default_search.fit(X, y, metadata=metadata, cv=KFold(3))
    assert_equal(default_search.score(X, y, metadata=estimator_weights),
                 default_search.score(X, y, metadata=Optional(weights.copy())))
    var X_eval: List[Float64] = [0, 3, 5]
    var y_eval: List[Float64] = [1, 2, 5]
    var eval_weights: List[Float64] = [1, 7, 2]
    assert_equal(
        default_search.score(X_eval, y_eval, metadata={"estimator_score": eval_weights.copy()}),
        default_search.score(X_eval, y_eval, metadata=Optional(eval_weights^)),
    )
    var short_weights: List[Float64] = [1]
    with assert_raises(contains="one value per sample"):
        _ = default_search.score(X, y, metadata={"estimator_score": short_weights^})
    assert_true(default_search.__sklearn_is_fitted__())

    _ = model.set_score_request(sample_weight=None)
    var unset_score = GridSearchCV[Adapter](model, grid, adapter)
    _ = unset_score.fit(X, y, metadata=metadata, cv=KFold(3))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset_score.score(X, y, metadata={"sample_weight": weights.copy()})

    var copied = grid_search.__sklearn_clone__()
    metadata["estimator_score"] = weights.copy()
    with assert_raises(contains="unexpected metadata estimator_score"):
        _ = copied.fit(X, y, metadata=metadata, cv=KFold(3))
    assert_false(copied.__sklearn_is_fitted__())
    var incomplete: List[Float64] = [1]
    var wrong_length = {"training": incomplete^}
    with assert_raises(contains="one value per sample"):
        _ = random_search.fit(X, y, metadata=wrong_length, groups=groups.copy())
    assert_false(random_search.__sklearn_is_fitted__())
    var names: List[String] = ["r2", "neg_mean_absolute_error"]
    var multi = Grid(
        model, grid, adapter, scoring=names, cv=GroupKFold(3), refit=String("r2"),
    )
    with assert_raises(contains="unexpected metadata estimator_score"):
        _ = multi.fit(X, y, metadata=metadata, groups=groups.copy())
    var fit_only = {"training": weights.copy()}
    _ = multi.fit(X, y, metadata=fit_only, groups=groups.copy())
    assert_equal(multi.n_splits_(), 3)
    assert_equal(multi.cv_results_().scores.metric_names, names)
    assert_equal(multi.score(X, y, metadata=empty), multi.score(X, y, metadata=Optional[List[Float64]]()))
    with assert_raises(contains="unexpected metadata training"):
        _ = multi.score(X, y, metadata=fit_only)
    var r2 = Adapter.Scorer("r2")
    _ = r2.set_score_request(sample_weight="scoring")
    var mae = Adapter.Scorer("neg_mean_absolute_error")
    _ = mae.set_score_request(sample_weight="other_metric")
    var scorers: List[Adapter.Scorer] = [r2^, mae^]
    var weighted_multi = GridSearchCV[Adapter](
        model, grid, adapter, scoring=scorers^, metric_names=names^,
        refit=String("r2"), error_score=ErrorPolicy(False, -123.0),
    )
    fit_only["scoring"] = weights.copy()
    _ = weighted_multi.fit(X, y, metadata=fit_only, cv=KFold(3))
    var evaluation_weights: List[Float64] = [1, 7, 2]
    var evaluation = {"scoring": evaluation_weights.copy()}
    assert_equal(
        weighted_multi.score(X_eval, y_eval, metadata=evaluation),
        weighted_multi.score(X_eval, y_eval, metadata=Optional(evaluation_weights.copy())),
    )
    with assert_raises(contains="unexpected metadata other_metric"):
        _ = weighted_multi.score(X_eval, y_eval, metadata={"other_metric": evaluation_weights^})
    with assert_raises(contains="one value per sample"):
        _ = weighted_multi.score(X_eval, y_eval, metadata={"scoring": weights.copy()})
    assert_true(weighted_multi.__sklearn_is_fitted__())
    fit_only["scoring"] = [1.0]
    with assert_raises(contains="one value per sample"):
        _ = weighted_multi.fit(X, y, metadata=fit_only, cv=KFold(3))
    assert_false(weighted_multi.__sklearn_is_fitted__())

    _ = model.set_fit_request(sample_weight=None)
    var unset = GridSearchCV[Adapter](model, grid, adapter)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset.fit(X, y, metadata={"sample_weight": weights.copy()})
    assert_false(model.__sklearn_is_fitted__())


def test_column_list_validation() raises:
    comptime Adapter = IsotonicCVAdapter[DType.float64, column_inputs=True]
    var model = IsotonicRegression(out_of_bounds="clip")
    var y: List[Float64] = [0, 1, 2]
    var X: List[List[Float64]] = [[0], [1], [2]]
    var invalid_rows: List[List[Float64]] = [[], [2, 3]]
    for bad_row in invalid_rows:
        var invalid = X.copy()
        invalid[2] = bad_row.copy()
        with assert_raises(contains="1 feature"):
            _ = cross_val_predict[Adapter](model, invalid, y, Adapter(), cv=KFold(3))
    var short_target: List[Float64] = [0, 1]
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples"):
        _ = cross_val_predict[Adapter](model, X, short_target, Adapter(), cv=KFold(3))
    _ = model.set_fit_request(sample_weight="training")
    var short_weights: List[Float64] = [1]
    with assert_raises(contains="one value per sample"):
        _ = cross_val_predict[Adapter](
            model, X, y, Adapter(), cv=KFold(3), metadata={"training": short_weights^},
        )


def test_column_list_search_refit() raises:
    comptime Adapter = IsotonicCVAdapter[DType.float64, column_inputs=True]
    var model = IsotonicRegression(out_of_bounds="clip")
    var X: List[List[Float64]] = [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9]]
    var y: List[Float64] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    var grid = Dict[String, List[IsotonicSearchValue]]()
    grid["y_max"] = [IsotonicSearchValue(9.0)]
    var search = GridSearchCV[Adapter](model, grid, Adapter())
    with assert_raises(contains="NotFittedError"):
        _ = search.predict(X)
    with assert_raises(contains="NotFittedError"):
        _ = search.transform(X)
    with assert_raises(contains="NotFittedError"):
        _ = search.transform_output(X)
    _ = search.fit(X, y)
    var query: List[List[Float64]] = [[4.5], [-1], [10], [0.5]]
    var expected: List[Float64] = [4.5, 0, 9, 0.5]
    var predicted: NDArray[DType.float64] = search.predict(query)
    assert_equal(predicted.ndim, 1)
    assert_equal(predicted.tolist(), expected)
    var transformed: NDArray[DType.float64] = search.transform(query)
    assert_equal(transformed.ndim, 1)
    assert_equal(transformed.tolist(), expected)
    var invalid: List[List[Float64]] = [[0, 1]]
    with assert_raises(contains="1 feature"):
        _ = search.predict(invalid)
    with assert_raises(contains="1 feature"):
        _ = search.transform(invalid)
    with assert_raises(contains="1 feature"):
        _ = search.transform_output(invalid)
    var empty = List[List[Float64]]()
    with assert_raises(contains="at least one sample"):
        _ = search.transform_output(empty)

    var no_refit = RandomizedSearchCV[Adapter](
        model, ParameterGrid[IsotonicSearchValue](grid), Adapter(),
        n_iter=1, random_state=7, refit=False,
    )
    _ = no_refit.fit(X, y)
    with assert_raises(contains="refit=True"):
        _ = no_refit.predict(query)
    with assert_raises(contains="refit=True"):
        _ = no_refit.transform(query)
    with assert_raises(contains="refit=True"):
        _ = no_refit.transform_output(query)


def main() raises:
    var reversed_x: List[Float64] = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
    var backing = array(reversed_x, [10])
    var X = backing.view_with_layout(Shape(10, 1), NDArrayStrides(-1, 1), 9)
    var y: List[Float64] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 9]
    var fit_weights: List[Float64] = [1, 2, 5, 3, 1, 4, 2, 4, 8, 6]
    var score_weights: List[Float64] = [5, 1, 9, 3, 6, 13, 8, 2, 4, 19]
    test_search[DType.float64, False](
        X, array(y, [10]), array(fit_weights, [10]), array(score_weights, [10]),
    )
    var oversized: List[Float64] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    var undersized: List[Float64] = [1]
    test_metadata_length[False](X, array(y, [10]), array(oversized, [11]), array(undersized, [1]))
    test_metadata_length[True](X.tolist(), y, oversized^, undersized^)

    var xs: List[Float32] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    var ys: List[Float32] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 9]
    var fw: List[Float32] = [1, 2, 5, 3, 1, 4, 2, 4, 8, 6]
    var sw: List[Float32] = [5, 1, 9, 3, 6, 13, 8, 2, 4, 19]
    test_search[DType.float32, True](xs, ys, fw^, sw^)
    test_validation()
    test_prediction_validation()
    test_named_metadata()
    test_explicit_scorer_metadata()
    test_prediction_metadata()
    test_named_prediction_entry_point()
    test_named_scoring_entry_point()
    test_search_named_metadata()
    test_multimetric_metadata_validation()
    test_column_list_validation()
    test_column_list_search_refit()
    print("PASS: isotonic model selection against pinned sklearn")
