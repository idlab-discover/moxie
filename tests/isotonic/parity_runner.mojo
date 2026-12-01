"""Read oracle fixtures produced by check_parity.py; no Python runtime."""
from std.sys import argv
from std.testing import assert_equal, assert_raises, assert_true
from numojo import NDArray, Shape, array
from moxie.base import get_tags
from moxie.compose import ColumnTable
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.isotonic_serialization import IsotonicRegressionSchema
from moxie.serialization import dumps, loads
from moxie.metadata_routing import (
    FitScoreMetadataRequestProvider,
    SampleWeightRequest,
    SampleWeightUpdate,
)
from std.math import isfinite, isnan
from moxie.isotonic import (
    IsotonicCVAdapter,
    IsotonicRegression,
    IsotonicSearchValue,
    Increasing,
    isotonic_regression,
    check_increasing,
)
from moxie.model_selection import (
    GridSearchCV, KFold, ParameterGrid, RandomizedSearchCV,
    CVResult, SearchResults, cross_val_predict, cross_val_score, cross_validate,
)


def vector[dtype: DType](text: String) raises -> List[Scalar[dtype]]:
    var result = List[Scalar[dtype]]()
    if text == "-":
        return result^
    for part in text.split(","):
        result.append(Scalar[dtype](Float64(String(part))))
    return result^


def column_list[dtype: DType](values: List[Scalar[dtype]]) -> List[List[Scalar[dtype]]]:
    var rows = List[List[Scalar[dtype]]](capacity=len(values))
    for value in values:
        rows.append([value])
    return rows^


def compare_table[dtype: DType](
    table: ColumnTable[dtype], name: String, expected: List[Scalar[dtype]], context: String,
) raises:
    var schema = table.schema()
    assert_equal(schema.names, [name.copy()])
    assert_equal(schema.dtypes, [String(dtype)])
    ref values = table.values()
    assert_equal(values.ndim, 2)
    assert_equal(values.shape[0], len(expected))
    assert_equal(values.shape[1], 1)
    compare(values.tolist(), expected, context)


def optional_number(text: String) raises -> Optional[Float64]:
    if text == "-":
        return None
    return Float64(text)


def optional_vector[dtype: DType](text: String) raises -> Optional[List[Scalar[dtype]]]:
    if text == "-":
        return None
    return vector[dtype](text)


def request_update(setting: String) -> SampleWeightUpdate:
    if setting == "-":
        return SampleWeightUpdate(None)
    if setting == "false" or setting == "true":
        return SampleWeightUpdate(setting == "true")
    return SampleWeightUpdate(setting.copy())


def check_serialized_request(request: SampleWeightRequest, expected: String) raises:
    var value = request.value()
    if expected == "-":
        assert_true(value.isa[NoneType]())
    elif expected == "false" or expected == "true":
        assert_equal(value[Bool], expected == "true")
    else:
        assert_equal(value[String], expected)


def route_sample_weight[E: FitScoreMetadataRequestProvider](
    estimator: E, method: String, metadata: Dict[String, Int],
) raises -> Optional[Int]:
    var requests = estimator.get_metadata_routing()
    if method == "fit":
        return requests.fit.route(metadata)
    return requests.score.route(metadata)


def check_routing[dtype: DType](method: String, setting: String, key: String, expected: String) raises:
    var model = IsotonicRegression[dtype]()
    var request = request_update(setting)
    if setting == "$UNCHANGED$":
        _ = model.set_fit_request(sample_weight=True).set_score_request(sample_weight=True)
    if method == "fit":
        _ = model.set_fit_request(sample_weight=request)
    else:
        _ = model.set_score_request(sample_weight=request)
    var metadata = Dict[String, Int]()
    if key == "sample_weight":
        metadata[key] = 1
    elif key == "_weights2":
        metadata[key] = 2
    if expected == "reject":
        with assert_raises(contains="UnsetMetadataPassedError"):
            _ = route_sample_weight(model, method, metadata)
    else:
        var routed = route_sample_weight(model, method, metadata)
        assert_equal(String(routed.or_else(0)) if routed else "-", expected)


def compare[dtype: DType](
    actual: List[Scalar[dtype]],
    expected: List[Scalar[dtype]],
    context: String,
    tolerance: Float64 = 2e-6 if dtype == DType.float32 else 2e-12,
) raises:
    if len(actual) != len(expected):
        raise Error(
            context
            + ": shape mismatch "
            + String(len(actual))
            + " != "
            + String(len(expected))
        )
    for i in range(len(actual)):
        if isnan(expected[i]) and isnan(actual[i]):
            continue
        if actual[i] == expected[i]:
            continue
        if (
            not isfinite(expected[i])
            or not isfinite(actual[i])
            or abs(Float64(actual[i]) - Float64(expected[i])) > tolerance * (1 + abs(Float64(expected[i])))
        ):
            raise Error(
                context
                + ": index "
                + String(i)
                + " actual="
                + String(actual[i])
                + " expected="
                + String(expected[i])
            )


def check_multimetric[dtype: DType, list_inputs: Bool](
    X: IsotonicCVAdapter[dtype, list_inputs].Scorer.Input,
    y: IsotonicCVAdapter[dtype, list_inputs].Scorer.Target,
    fit_weights: IsotonicCVAdapter[dtype, list_inputs].Scorer.Target,
    score_weights: Optional[IsotonicCVAdapter[dtype, list_inputs].Scorer.Target],
    test_scores: List[Float64], train_scores: List[Float64], context: String,
) raises:
    comptime Adapter = IsotonicCVAdapter[dtype, list_inputs]
    comptime tolerance = 2e-6 if dtype == DType.float32 else 2e-12
    var model = IsotonicRegression[dtype](out_of_bounds="clip")
    _ = model.set_fit_request(sample_weight="training").set_score_request(sample_weight="unused")
    var metadata = {"training": fit_weights.copy()}
    var names: List[String]
    var result: CVResult[IsotonicRegression[dtype]]
    if score_weights:
        metadata["scoring"] = score_weights.value().copy()
        var mse = Adapter.Scorer("neg_mean_squared_error")
        var r2 = Adapter.Scorer("r2")
        _ = mse.set_score_request(sample_weight="scoring")
        _ = r2.set_score_request(sample_weight="training")
        var scorers: List[Adapter.Scorer] = [mse^, r2^, Adapter.Scorer("neg_mean_absolute_error")]
        names = ["mse", "weighted_r2", "mae"]
        result = cross_validate[Adapter](
            model, X, y, Adapter(), scorers, names, metadata=metadata,
            cv=KFold(), return_train_score=True,
        )
    else:
        names = ["neg_mean_absolute_error", "r2"]
        result = cross_validate[Adapter](
            model, X, y, Adapter(), scoring=names, metadata=metadata,
            return_train_score=True,
        )
    assert_equal(result.scores.metric_names, names)
    compare(result.scores.test_scores.tolist(), test_scores, context + " test scores", tolerance)
    compare(result.scores.train_scores.value().tolist(), train_scores,
            context + " train scores", tolerance)


def check_multimetric_search[dtype: DType, list_inputs: Bool](
    X: IsotonicCVAdapter[dtype, list_inputs].Scorer.Input,
    y: IsotonicCVAdapter[dtype, list_inputs].Scorer.Target,
    fit_weights: IsotonicCVAdapter[dtype, list_inputs].Scorer.Target,
    score_weights: Optional[IsotonicCVAdapter[dtype, list_inputs].Scorer.Target],
    X_eval: IsotonicCVAdapter[dtype, list_inputs].Scorer.Input,
    y_eval: IsotonicCVAdapter[dtype, list_inputs].Scorer.Target,
    eval_weights: Optional[IsotonicCVAdapter[dtype, list_inputs].Scorer.Target],
    expected: List[List[Float64]], predictions: List[List[Scalar[dtype]]], context: String,
) raises:
    comptime Adapter = IsotonicCVAdapter[dtype, list_inputs]
    comptime Grid = GridSearchCV[Adapter]
    comptime Random = RandomizedSearchCV[Adapter]
    comptime tolerance = 2e-6 if dtype == DType.float32 else 2e-12
    var model = IsotonicRegression[dtype](out_of_bounds="clip")
    _ = model.set_fit_request(sample_weight="training").set_score_request(sample_weight="unused")
    var metadata = {"training": fit_weights.copy()}
    var space = {"y_max": List[IsotonicSearchValue]([IsotonicSearchValue(4.0), IsotonicSearchValue(8.0)])}
    var grid: Grid
    var random: Random
    if score_weights:
        metadata["scoring"] = score_weights.value().copy()
        var mse = Adapter.Scorer("neg_mean_squared_error")
        var r2 = Adapter.Scorer("r2")
        _ = mse.set_score_request(sample_weight="scoring")
        _ = r2.set_score_request(sample_weight="training")
        var scorers: List[Adapter.Scorer] = [mse^, r2^, Adapter.Scorer("neg_mean_absolute_error")]
        var names: List[String] = ["mse", "weighted_r2", "mae"]
        grid = Grid(
            model, space, Adapter(), scoring=scorers.copy(), metric_names=names.copy(),
            refit=String("weighted_r2"), return_train_score=True,
        )
        random = Random(
            model, ParameterGrid[IsotonicSearchValue](space), Adapter(),
            scoring=scorers^, metric_names=names^, refit=String("weighted_r2"),
            n_iter=2, random_state=7, return_train_score=True,
        )
    else:
        var names: List[String] = ["neg_mean_absolute_error", "r2"]
        grid = Grid(
            model, space, Adapter(), scoring=names, refit=names[1], return_train_score=True,
        )
        random = Random(
            model, ParameterGrid[IsotonicSearchValue](space), Adapter(),
            scoring=names, refit=names[1], n_iter=2, random_state=7, return_train_score=True,
        )
    _ = grid.fit(X, y, metadata=metadata)
    _ = random.fit(X, y, metadata=metadata, cv=KFold())
    var evaluation = Dict[String, Adapter.Scorer.Target]()
    if eval_weights:
        evaluation["training"] = eval_weights.value().copy()
    compare(
        [grid.score(X_eval, y_eval, metadata=evaluation),
         random.score(X_eval, y_eval, metadata=evaluation)],
        expected[6], context + " evaluation scores", tolerance,
    )
    var results: List[SearchResults[IsotonicSearchValue]] = [grid.cv_results_(), random.cv_results_()]
    for i in range(len(results)):
        compare(results[i].scores.test_scores.tolist(), expected[i * 3],
                context + " search test scores", tolerance)
        compare(results[i].scores.train_scores.value().tolist(), expected[i * 3 + 1],
                context + " search train scores", tolerance)
    assert_equal(grid.best_index_(), Int(expected[2][0]))
    assert_equal(random.best_index_(), Int(expected[5][0]))
    compare(grid.predict(X).tolist(), predictions[0], context + " grid refit")
    compare(random.predict(X).tolist(), predictions[1], context + " random refit")


def check_named_scorer[
    dtype: DType, list_inputs: Bool, column_inputs: Bool = False,
](
    X: IsotonicCVAdapter[dtype, list_inputs, column_inputs].Scorer.Input,
    y: IsotonicCVAdapter[dtype, list_inputs, column_inputs].Scorer.Target,
    fit_weights: IsotonicCVAdapter[dtype, list_inputs, column_inputs].Scorer.Target,
    score_weights: IsotonicCVAdapter[dtype, list_inputs, column_inputs].Scorer.Target,
    name: String, folds: List[Float64], candidates: List[Float64],
    best_index: Int, prediction: List[Scalar[dtype]], train_scores: List[Float64],
    named_test_scores: List[Float64], named_train_scores: List[Float64],
    named_grid_test: List[Float64], named_grid_train: List[Float64],
    named_best: Int, named_prediction: List[Scalar[dtype]],
    refit_score: Float64, named_refit_score: Float64, context: String,
) raises:
    comptime Adapter = IsotonicCVAdapter[dtype, list_inputs, column_inputs]
    comptime tolerance = 2e-6 if dtype == DType.float32 else 2e-12
    var model = IsotonicRegression[dtype](out_of_bounds="clip")
    var adapter = Adapter()
    var scorer = Adapter.Scorer(name.copy())
    _ = model.set_fit_request(sample_weight="training").set_score_request(sample_weight="unused")
    _ = scorer.set_score_request(sample_weight="scoring")
    var metadata = Dict[String, Adapter.Scorer.Target]()
    metadata["training"] = fit_weights.copy()
    metadata["scoring"] = score_weights.copy()
    var scores = cross_val_score[Adapter](
        model, X, y, adapter, scoring=name.copy(),
        fit_metadata=fit_weights.copy(), score_metadata=score_weights.copy(),
    )
    compare(scores.tolist(), folds, context + " folds", tolerance)
    var routed_scores = cross_val_score[Adapter](
        model, X, y, adapter, scoring=scorer.copy(), metadata=metadata, cv=KFold(),
    )
    compare(routed_scores.tolist(), folds, context + " scorer-routed folds", tolerance)
    var validated = cross_validate[Adapter](
        model, X, y, adapter, scoring=scorer.copy(), metadata=metadata, cv=KFold(),
        return_train_score=True,
    )
    compare(validated.scores.test_scores.tolist(), folds, context + " test scores", tolerance)
    compare(validated.scores.train_scores.value().tolist(), train_scores,
            context + " train scores", tolerance)
    var fit_only = Dict[String, Adapter.Scorer.Target]()
    fit_only["training"] = fit_weights.copy()
    var named_scores = cross_val_score[Adapter](
        model, X, y, adapter, scoring=name, metadata=fit_only, cv=KFold(),
    )
    compare(named_scores.tolist(), named_test_scores, context + " name-routed folds", tolerance)
    var named_validation = cross_validate[Adapter](
        model, X, y, adapter, scoring=name, metadata=fit_only, return_train_score=True,
    )
    compare(named_validation.scores.test_scores.tolist(), named_test_scores,
            context + " name-routed test scores", tolerance)
    compare(named_validation.scores.train_scores.value().tolist(), named_train_scores,
            context + " name-routed train scores", tolerance)
    var grid = Dict[String, List[IsotonicSearchValue]]()
    grid["y_max"] = [IsotonicSearchValue(4.0), IsotonicSearchValue(8.0)]
    var named_search = GridSearchCV[Adapter](model, grid, adapter, scoring=name.copy())
    _ = named_search.fit(X, y, fit_weights.copy(), score_weights.copy())
    compare(named_search.cv_results_().mean_test_score.tolist(), candidates,
            context + " named candidate scores", tolerance)
    var routed_grid = GridSearchCV[Adapter](
        model, grid, adapter, scoring=name.copy(), cv=adapter.default_cv(X, y),
        return_train_score=True,
    )
    _ = routed_grid.fit(X, y, metadata=fit_only)
    var random = RandomizedSearchCV[Adapter](
        model, ParameterGrid[IsotonicSearchValue](grid), adapter, scoring=name.copy(),
        n_iter=2, random_state=7, return_train_score=True,
    )
    _ = random.fit(X, y, metadata=fit_only, cv=KFold())
    for result in [routed_grid.cv_results_(), random.cv_results_()]:
        compare(result.scores.test_scores.tolist(), named_grid_test,
                context + " named search test scores", tolerance)
        compare(result.scores.train_scores.value().tolist(), named_grid_train,
                context + " named search train scores", tolerance)
    assert_equal(routed_grid.best_index_(), named_best)
    assert_equal(random.best_index_(), named_best)
    var no_metadata = Dict[String, Adapter.Scorer.Target]()
    compare([routed_grid.score(X, y, metadata=no_metadata),
             random.score(X, y, metadata=no_metadata)],
            [named_refit_score, named_refit_score], context + " string refit scores", tolerance)
    compare(routed_grid.predict(X).tolist(), named_prediction,
            context + " named grid refit", tolerance)
    compare(random.predict(X).tolist(), named_prediction,
            context + " named random refit", tolerance)
    var grid_projection: NDArray[dtype] = routed_grid.transform(X)
    var random_projection: NDArray[dtype] = random.transform(X)
    assert_equal(grid_projection.ndim, 1, context)
    assert_equal(random_projection.ndim, 1, context)
    compare(grid_projection.tolist(), named_prediction, context + " grid transform", tolerance)
    compare(random_projection.tolist(), named_prediction, context + " random transform", tolerance)
    var search = GridSearchCV[Adapter](
        model, grid, adapter, scoring=List[Adapter.Scorer]([scorer.copy()]),
    )
    _ = search.fit(X, y, metadata=metadata)
    compare(search.cv_results_().mean_test_score.tolist(), candidates,
            context + " candidate scores", tolerance)
    assert_equal(search.best_index_(), best_index)
    var score_only = Dict[String, Adapter.Scorer.Target]()
    score_only["scoring"] = score_weights.copy()
    var weighted_random = RandomizedSearchCV[Adapter](
        model, ParameterGrid[IsotonicSearchValue](grid), adapter,
        scoring=List[Adapter.Scorer]([scorer^]), n_iter=2, random_state=7,
    )
    _ = weighted_random.fit(X, y, metadata=metadata)
    compare([search.score(X, y, metadata=score_only),
             weighted_random.score(X, y, metadata=score_only)],
            [refit_score, refit_score], context + " weighted refit scores", tolerance)
    compare(search.predict(X).tolist(), prediction, context + " refit", tolerance)
    compare(weighted_random.predict(X).tolist(), prediction, context + " random refit", tolerance)
    compare(search.transform(X).tolist(), prediction, context + " weighted grid transform", tolerance)
    compare(weighted_random.transform(X).tolist(), prediction,
            context + " weighted random transform", tolerance)


def check_cv_predictions[dtype: DType](
    x: List[Scalar[dtype]],
    y: List[Scalar[dtype]],
    weights: Optional[List[Scalar[dtype]]],
    mode: String,
    expected: List[Scalar[dtype]],
    context: String,
    weight_name: String = "",
) raises:
    comptime DenseAdapter = IsotonicCVAdapter[dtype]
    comptime ListAdapter = IsotonicCVAdapter[dtype, list_inputs=True]
    var model = IsotonicRegression[dtype](out_of_bounds=mode.copy())
    var adapter = ListAdapter()
    var folds = adapter.default_cv(x, y)
    folds.reverse()
    var list_metadata = Dict[String, List[Scalar[dtype]]]()
    if weight_name != "":
        _ = model.set_fit_request(sample_weight=weight_name.copy())
        if weight_name != "sample_weight":
            _ = model.set_score_request(sample_weight="scoring")
        list_metadata[weight_name] = weights.value().copy()
    var list_prediction = (
        cross_val_predict[ListAdapter](
            model, x, y, adapter, cv=folds^, metadata=list_metadata,
        )
        if list_metadata else
        cross_val_predict[ListAdapter](model, x, y, adapter, folds, weights)
    )
    assert_equal(list_prediction.ndim, 1, context)
    compare(list_prediction.tolist(), expected, context)

    comptime ColumnAdapter = IsotonicCVAdapter[dtype, column_inputs=True]
    var features = column_list(x)
    var column_list_prediction = (
        cross_val_predict[ColumnAdapter](
            model, features, y, ColumnAdapter(), cv=KFold(), metadata=list_metadata,
        )
        if list_metadata else
        cross_val_predict[ColumnAdapter](
            model, features, y, ColumnAdapter(), fit_metadata=weights,
        )
    )
    assert_equal(column_list_prediction.ndim, 1, context)
    compare(column_list_prediction.tolist(), expected, context + " column List")

    var target = array(y, [len(y)])
    var vector = array(x, [len(x)])
    var column = array(x, [len(x), 1])
    var dense_adapter = DenseAdapter()
    var dense_weights: Optional[NDArray[dtype]] = None
    var dense_metadata = Dict[String, NDArray[dtype]]()
    if weights:
        ref values = weights.value()
        var dense = array(values, [len(values)])
        if weight_name != "":
            dense_metadata[weight_name] = dense^
        else:
            dense_weights = dense^
    var vector_prediction = (
        cross_val_predict[DenseAdapter](
            model, vector, target, dense_adapter, metadata=dense_metadata,
        )
        if dense_metadata else
        cross_val_predict[DenseAdapter](model, vector, target, dense_adapter, fit_metadata=dense_weights)
    )
    var column_prediction = (
        cross_val_predict[DenseAdapter](
            model, column, target, dense_adapter, cv=KFold(), metadata=dense_metadata,
        )
        if dense_metadata else
        cross_val_predict[DenseAdapter](
            model, column, target, dense_adapter, cv=KFold(), fit_metadata=dense_weights,
        )
    )
    assert_equal(vector_prediction.ndim, 1, context)
    assert_equal(column_prediction.ndim, 1, context)
    compare(vector_prediction.tolist(), expected, context)
    compare(column_prediction.tolist(), expected, context)


def check_search_selected_output[
    fields_origin: ImmOrigin, //, dtype: DType, list_inputs: Bool, column_inputs: Bool,
](
    fields: List[StringSpan[fields_origin]], context: String,
) raises:
    comptime Estimator = IsotonicRegression[dtype]
    comptime Adapter = IsotonicCVAdapter[dtype, list_inputs, column_inputs]
    comptime Input = Adapter.Scorer.Input
    comptime Target = Adapter.Scorer.Target
    comptime Table = Estimator.LabeledOutput
    comptime Dense = NDArray[dtype]
    var x = vector[dtype](String(fields[1]))
    var y = vector[dtype](String(fields[2]))
    var query = vector[dtype](String(fields[3]))
    var X: Input
    var target: Target
    var queries: Input
    comptime if column_inputs:
        X = rebind_var[Input](column_list(x))
        target = rebind_var[Target](y^)
        queries = rebind_var[Input](column_list(query))
    elif list_inputs:
        X = rebind_var[Input](x^)
        target = rebind_var[Target](y^)
        queries = rebind_var[Input](query^)
    else:
        X = rebind_var[Input](array(x, [len(x), 1]))
        target = rebind_var[Target](array(y, [len(y)]))
        queries = rebind_var[Input](array(query, [len(query)]))
    var model = Estimator(out_of_bounds="clip")
    var column = String(fields[5])
    if column != "-":
        _ = model.set_output(transform="table")
    var space = Dict[String, List[IsotonicSearchValue]]()
    space["y_max"] = [IsotonicSearchValue(4.0)]
    var result: Estimator.TransformOutput
    if fields[4] == "grid":
        var search = GridSearchCV[Adapter](model, space, Adapter())
        with assert_raises(contains="NotFittedError"):
            _ = search.transform_output(queries)
        result = search.fit(X, target).transform_output(queries)
    else:
        var grid = ParameterGrid[IsotonicSearchValue](space)
        var search = RandomizedSearchCV[Adapter](
            model, grid, Adapter(), n_iter=1, random_state=7,
        )
        result = search.fit(X, target).transform_output(queries)
        var no_refit = RandomizedSearchCV[Adapter](
            model, grid, Adapter(), n_iter=1, random_state=7, refit=False,
        )
        _ = no_refit.fit(X, target)
        with assert_raises(contains="refit=True"):
            _ = no_refit.transform_output(queries)
    var expected = vector[dtype](String(fields[6]))
    if column != "-":
        assert_true(result.isa[Table](), context)
        compare_table(result[Table], column, expected, context)
    else:
        assert_true(result.isa[Dense](), context)
        ref values = result[Dense]
        assert_equal(values.ndim, 1)
        compare(values.tolist(), expected, context)


def run_cases[dtype: DType]() raises:
    # The comparator must reject finite/NaN mismatches in either direction.
    with assert_raises():
        compare([1.0], [Float64("nan")], "comparator")
    with assert_raises():
        compare([Float64("nan")], [1.0], "comparator")
    with assert_raises():
        compare([1.0], [Float64("inf")], "comparator")
    var args = argv()
    var data: String
    with open(args[1], "r") as f:
        data = f.read()
    var count = 0
    for line in data.split("\n"):
        if line == "":
            continue
        var fields = line.split("|")
        var kind = String(fields[0])
        var context = kind + " case " + String(count)
        if kind == "routing":
            check_routing[dtype](String(fields[1]), String(fields[2]), String(fields[3]), String(fields[4]))
        elif kind == "search_selected_output":
            if fields[7] == "column":
                check_search_selected_output[dtype, False, True](fields, context)
            elif fields[7] == "list":
                check_search_selected_output[dtype, True, False](fields, context)
            else:
                check_search_selected_output[dtype, False, False](fields, context)
        elif kind == "model_selection_predict":
            check_cv_predictions(
                vector[dtype](String(fields[1])),
                vector[dtype](String(fields[2])),
                optional_vector[dtype](String(fields[3])),
                String(fields[4]),
                vector[dtype](String(fields[5])),
                context,
                String(fields[6]) if len(fields) > 6 else "",
            )
        elif kind == "model_selection_aliases":
            comptime Adapter = IsotonicCVAdapter[dtype]
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var X = array(x, [len(x), 1])
            var target = array(y, [len(y)])
            var fit_weights = vector[dtype](String(fields[3]))
            var score_weights = vector[dtype](String(fields[4]))
            var score_alias = String(fields[5])
            var metadata = Dict[String, NDArray[dtype]]()
            metadata["training"] = array(fit_weights, [len(fit_weights)])
            if score_alias != "training":
                metadata[score_alias] = array(score_weights, [len(score_weights)])
            var model = IsotonicRegression[dtype](out_of_bounds="clip")
            _ = model.set_fit_request(sample_weight="training").set_score_request(
                sample_weight=score_alias,
            )
            var adapter = Adapter()
            var scores = cross_val_score[Adapter](
                model, X, target, adapter, metadata=metadata,
            )
            comptime tolerance = 2e-6 if dtype == DType.float32 else 2e-12
            compare(scores.tolist(), vector[DType.float64](String(fields[6])),
                    context + " folds", tolerance)
            var validated = cross_validate[Adapter](
                model, X, target, adapter, metadata=metadata, return_train_score=True,
            )
            compare(validated.scores.test_scores.tolist(), vector[DType.float64](String(fields[6])),
                    context + " test scores", tolerance)
            compare(validated.scores.train_scores.value().tolist(),
                    vector[DType.float64](String(fields[10])), context + " train scores", tolerance)
            var grid = Dict[String, List[IsotonicSearchValue]]()
            grid["y_max"] = [IsotonicSearchValue(4.0), IsotonicSearchValue(8.0)]
            var search = GridSearchCV[Adapter](model, grid, adapter)
            _ = search.fit(X, target, metadata=metadata)
            var results = search.cv_results_()
            compare(results.mean_test_score.tolist(), vector[DType.float64](String(fields[7])),
                    context + " candidate scores", tolerance)
            assert_equal(String(search.best_index_()), String(fields[8]))
            compare(search.predict(X).tolist(), vector[dtype](String(fields[9])), context + " refit")
            var score_only = {score_alias: array(score_weights, [len(score_weights)])}
            compare([search.score(X, target, metadata=score_only)],
                    vector[DType.float64](String(fields[11])), context + " refit score", tolerance)
        elif kind == "model_selection_multimetric":
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var fit = vector[dtype](String(fields[3]))
            var score = optional_vector[dtype](String(fields[4]))
            var test_scores = vector[DType.float64](String(fields[5]))
            var train_scores = vector[DType.float64](String(fields[6]))
            check_multimetric[dtype, True](x, y, fit, score, test_scores, train_scores, context)
            var dense_score: Optional[NDArray[dtype]] = None
            if score:
                dense_score = array(score.value(), [len(score.value())])
            check_multimetric[dtype, False](
                array(x, [len(x), 1]), array(y, [len(y)]), array(fit, [len(fit)]),
                dense_score, test_scores, train_scores, context,
            )
        elif kind == "model_selection_multimetric_search":
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var fit = vector[dtype](String(fields[3]))
            var score = optional_vector[dtype](String(fields[4]))
            var expected = List[List[Float64]]()
            var predictions = List[List[Scalar[dtype]]]()
            for base in [5, 9]:
                for offset in range(3):
                    expected.append(vector[DType.float64](String(fields[base + offset])))
                predictions.append(vector[dtype](String(fields[base + 3])))
            var x_eval = vector[dtype](String(fields[13]))
            var y_eval = vector[dtype](String(fields[14]))
            var eval_weights = optional_vector[dtype](String(fields[15]))
            expected.append(vector[DType.float64](String(fields[16])))
            check_multimetric_search[dtype, True](
                x, y, fit, score, x_eval, y_eval, eval_weights, expected, predictions, context,
            )
            var dense_score: Optional[NDArray[dtype]] = None
            if score:
                dense_score = array(score.value(), [len(score.value())])
            var dense_eval: Optional[NDArray[dtype]] = None
            if eval_weights:
                dense_eval = array(eval_weights.value(), [len(eval_weights.value())])
            check_multimetric_search[dtype, False](
                array(x, [len(x), 1]), array(y, [len(y)]), array(fit, [len(fit)]),
                dense_score, array(x_eval, [len(x_eval), 1]), array(y_eval, [len(y_eval)]),
                dense_eval, expected, predictions, context,
            )
        elif kind == "model_selection_named":
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var fit = vector[dtype](String(fields[3]))
            var score = vector[dtype](String(fields[4]))
            var name = String(fields[5])
            var folds = vector[DType.float64](String(fields[6]))
            var candidates = vector[DType.float64](String(fields[7]))
            var best = Int(String(fields[8]))
            var prediction = vector[dtype](String(fields[9]))
            var train_scores = vector[DType.float64](String(fields[10]))
            var named_test = vector[DType.float64](String(fields[11]))
            var named_train = vector[DType.float64](String(fields[12]))
            var named_grid_test = vector[DType.float64](String(fields[13]))
            var named_grid_train = vector[DType.float64](String(fields[14]))
            var named_best = Int(String(fields[15]))
            var named_prediction = vector[dtype](String(fields[16]))
            var refit_score = vector[DType.float64](String(fields[17]))[0]
            var named_refit_score = vector[DType.float64](String(fields[18]))[0]
            check_named_scorer[dtype, True](
                x, y, fit, score, name, folds, candidates, best, prediction, train_scores,
                named_test, named_train, named_grid_test, named_grid_train,
                named_best, named_prediction, refit_score, named_refit_score, context,
            )
            check_named_scorer[dtype, False, True](
                column_list(x), y, fit, score, name, folds, candidates, best, prediction,
                train_scores, named_test, named_train, named_grid_test, named_grid_train,
                named_best, named_prediction, refit_score, named_refit_score,
                context + " column List",
            )
            check_named_scorer[dtype, False](
                array(x, [len(x), 1]), array(y, [len(y)]),
                array(fit, [len(fit)]), array(score, [len(score)]),
                name, folds, candidates, best, prediction, train_scores,
                named_test, named_train, named_grid_test, named_grid_train,
                named_best, named_prediction, refit_score, named_refit_score, context,
            )
        elif kind == "tags":
            var model = IsotonicRegression[dtype]()
            if fields[1] == "true":
                var x: List[Scalar[dtype]] = [0, 1]
                _ = model.fit(array(x, [2, 1]), array(x, [2]))
            var tags = get_tags(model)
            assert_equal(tags.input_tags.one_d_array, fields[2] == "true", msg=context)
            assert_equal(tags.input_tags.two_d_array, fields[3] == "true", msg=context)
            assert_equal(tags._skip_test, fields[4] == "true", msg=context)
            var target_tags = tags.target_tags.value()
            assert_equal(target_tags.required, fields[5] == "true", msg=context)
            assert_equal(target_tags.single_output, fields[6] == "true", msg=context)
            assert_equal(target_tags.multi_output, fields[7] == "true", msg=context)
        elif kind == "serialized_requests":
            comptime Schema = IsotonicRegressionSchema[dtype]
            var model = IsotonicRegression[dtype]()
            _ = model.set_fit_request(sample_weight=request_update(String(fields[2])))
            _ = model.set_score_request(sample_weight=request_update(String(fields[3])))
            var fitted = fields[1] == "true"
            if fitted:
                var x: List[Scalar[dtype]] = [0, 1]
                _ = model.fit(x, x)
            var restored = Schema.decode(loads(dumps(Schema.encode(model))))
            assert_equal(restored.__sklearn_is_fitted__(), fitted)
            var routing = restored.get_metadata_routing()
            check_serialized_request(routing.fit, String(fields[4]))
            check_serialized_request(routing.score, String(fields[5]))
        elif kind == "kernel":
            var y = vector[dtype](String(fields[1]))
            var weights = optional_vector[dtype](String(fields[2]))
            var lower = optional_number(String(fields[3]))
            var upper = optional_number(String(fields[4]))
            var increasing = fields[5] == "true"
            var expected = vector[dtype](String(fields[6]))
            var result = isotonic_regression(
                y, sample_weight=weights, y_min=lower, y_max=upper,
                increasing=increasing,
            )
            compare(result, expected, context + " List")
            var dense_weights: Optional[NDArray[dtype]] = None
            if weights:
                ref values = weights.value()
                var borrowed_result = isotonic_regression(
                    y, sample_weight=values, y_min=lower, y_max=upper,
                    increasing=increasing,
                )
                compare(borrowed_result, expected, context + " borrowed List weights")
                dense_weights = array(values, [len(values)])
            var dense_result: NDArray[dtype] = isotonic_regression(
                array(y, [len(y)]), sample_weight=dense_weights,
                y_min=lower, y_max=upper, increasing=increasing,
            )
            assert_equal(dense_result.ndim, 1, context)
            compare(dense_result.tolist(), expected, context + " NDArray")
        elif kind == "scalar_kernel_weight":
            var y = vector[dtype](String(fields[1]))
            var values = array(y, [len(y)])
            var weight = Scalar[dtype](Float64(String(fields[2])))
            var scalar_weight = array([weight], [1])[0]
            if fields[3] == "positive":
                with assert_raises(contains="must be positive"):
                    _ = isotonic_regression(values, sample_weight=scalar_weight)
            elif fields[3] == "length":
                with assert_raises(contains="inconsistent number of sample weights"):
                    _ = isotonic_regression(values, sample_weight=scalar_weight)
            else:
                var result = isotonic_regression(values, sample_weight=scalar_weight)
                assert_equal(result.ndim, 1, context)
                compare(result.tolist(), vector[dtype](String(fields[3])), context)
        elif kind == "direction":
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            if fields[3] == "error":
                with assert_raises(contains="inconsistent numbers of samples"):
                    _ = check_increasing(x, y)
            else:
                assert_equal(check_increasing(x, y), fields[3] == "true")
        elif kind == "dense_direction":
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var x_shape: List[Int] = [len(x)]
            var y_shape: List[Int] = [len(y)]
            if fields[4] == "true":
                x_shape.append(1)
            if fields[5] == "true":
                y_shape.append(1)
            var features = array(x, x_shape)
            var target = array(y, y_shape)
            if fields[3] == "error":
                with assert_raises(contains="inconsistent numbers of samples"):
                    _ = check_increasing(features, target)
            else:
                assert_equal(check_increasing(features, target), fields[3] == "true")
        elif kind == "score_warnings":
            var model = IsotonicRegression[dtype]()
            var train_x: List[Scalar[dtype]] = [0, 1]
            var train_y: List[Scalar[dtype]] = [1, 2]
            _ = model.fit(train_x, train_y)
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var kind_of_input = fields[4]
            var actual: Float64
            if kind_of_input == "list":
                actual = model.score(x, y)
            elif kind_of_input == "column":
                var column = List[List[Scalar[dtype]]]()
                for value in x:
                    column.append([value])
                actual = model.score(column, y)
            else:
                var X = array(x, [len(x), 1])
                var target = array(y, [len(y)])
                if kind_of_input == "array_weighted":
                    var weights = vector[dtype](String(fields[3]))
                    var weight_array = array(weights, [len(weights)])
                    if fields[5] == "error":
                        with assert_raises(contains="score weights must not sum to zero"):
                            _ = model.score(X, target, weight_array)
                        count += 1
                        continue
                    actual = model.score(X, target, weight_array)
                else:
                    actual = model.score(X, target)
            var expected = Float64(String(fields[5]))
            if isnan(expected):
                assert_equal(isnan(actual), True, context)
            else:
                assert_equal(actual, expected, context)
        elif kind == "fit_warnings":
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var direction = Increasing(True)
            if fields[3] == "auto":
                direction = Increasing(String("auto"))
            var model = IsotonicRegression[dtype](increasing=direction^)
            if fields[4] == "-":
                _ = model.fit(x, y)
            else:
                _ = model.fit(x, y, sample_weight=vector[dtype](String(fields[4])))
            assert_equal(model.increasing_, fields[5] == "true")
            assert_equal(2 * len(model.fit_warnings), len(fields) - 6, context)
            for i in range(len(model.fit_warnings)):
                assert_equal(model.fit_warnings[i].category, String(fields[6 + 2 * i]), context)
                assert_equal(model.fit_warnings[i].message, String(fields[7 + 2 * i]), context)
        elif kind == "interpolator":
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var model = IsotonicRegression[dtype](out_of_bounds=String(fields[3]))
            _ = model.fit(x, y)
            var query = vector[dtype](String(fields[4]))
            var query_array = array(query, [len(query)])
            if fields[5] == "error":
                with assert_raises(contains="outside the interpolation range"):
                    _ = model.f_(query)
                with assert_raises(contains="outside the interpolation range"):
                    _ = model.f_(query_array)
            else:
                var expected = vector[dtype](String(fields[5]))
                var predictions = model.f_(query_array)
                assert_equal(predictions.ndim, 1)
                compare(predictions.tolist(), expected, context + " NDArray")
                compare(model.f_(query), expected, context + " List")
        elif kind == "interpolator_shape":
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var model = IsotonicRegression[dtype](out_of_bounds=String(fields[3]))
            _ = model.fit(x, y)
            var values = vector[dtype](String(fields[4]))
            var shape = Shape()
            if String(fields[5]) != "-":
                var dimensions = List[Int]()
                for part in fields[5].split(","):
                    dimensions.append(Int(String(part)))
                shape = Shape(dimensions)
            var query = array(values, [1])[0] if shape.ndim == 0 else array(values, shape.tolist())
            if fields[6] == "rank error":
                with assert_raises(contains="single-knot interpolator requires a 1d query"):
                    _ = model.f_(query)
            elif fields[6] == "bounds error":
                with assert_raises(contains="outside the interpolation range"):
                    _ = model.f_(query)
            else:
                var result = model.f_(query)
                assert_equal(result.shape.tolist(), shape.tolist(), context)
                compare(result.tolist(), vector[dtype](String(fields[6])), context)
        elif kind == "default_output":
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var column = array(x, [len(x), 1])
            var target = array(y, [len(y)])
            var model = IsotonicRegression[dtype]()
            var fitted = model.set_output(transform="default").fit_transform(column, target)
            var transformed = model.set_output(transform=None).transform(column)
            var predicted = model.predict(column)
            var selected_fit = model.fit_transform_output(column, target)
            var selected_transform = model.transform_output(column)
            assert_true(selected_fit.isa[NDArray[dtype]](), context)
            assert_true(selected_transform.isa[NDArray[dtype]](), context)
            assert_equal(fitted.ndim, 1)
            assert_equal(transformed.ndim, 1)
            assert_equal(predicted.ndim, 1)
            compare(fitted.tolist(), vector[dtype](String(fields[3])), context + " fit_transform")
            compare(transformed.tolist(), vector[dtype](String(fields[4])), context + " transform")
            compare(predicted.tolist(), vector[dtype](String(fields[5])), context + " predict")
            compare(selected_fit[NDArray[dtype]].tolist(), fitted.tolist(), context + " selected fit")
            compare(selected_transform[NDArray[dtype]].tolist(), transformed.tolist(), context + " selected transform")
            var rows = column_list(x)
            var from_list = model.fit_transform_output(x, y)
            var from_column = model.fit_transform_output(rows, y, sample_weight=None)
            var query_list = model.transform_output(x)
            var query_column = model.transform_output(rows)
            for result in [from_list^, from_column^, query_list^, query_column^]:
                assert_true(result.isa[NDArray[dtype]](), context)
                ref values = result[NDArray[dtype]]
                assert_equal(values.shape.tolist(), [len(x)], context)
                compare(values.tolist(), fitted.tolist(), context + " List output")
        elif kind == "optional_fit_weights":
            var x = vector[dtype](String(fields[1]))
            var X = array(x, [len(x), 1])
            var y = vector[dtype](String(fields[2]))
            var target = array(y, [len(y)])
            var weights: Optional[NDArray[dtype]] = None
            var list_weights: Optional[List[Scalar[dtype]]] = None
            if String(fields[3]) != "-":
                var values = vector[dtype](String(fields[3]))
                weights = array(values, [len(values)])
                list_weights = values^
            var model = IsotonicRegression[dtype]()
            var expected = vector[dtype](String(fields[4]))
            var fitted = model.fit_transform(X, target, sample_weight=weights)
            assert_equal(fitted.shape.tolist(), [len(x)], context)
            compare(fitted.tolist(), expected, context + " fit_transform")
            var predicted = model.fit(X, target, sample_weight=weights).predict(X)
            compare(predicted.tolist(), expected, context + " fit")
            var rows = column_list(x)
            compare(model.fit(x, y, sample_weight=list_weights).predict(x),
                    expected, context + " List fit")
            compare(model.fit(rows, y, sample_weight=list_weights).predict(rows),
                    expected, context + " column List fit")
            compare(model.fit_transform(x, y, sample_weight=list_weights),
                    expected, context + " List fit_transform")
            compare(model.fit_transform(rows, y, sample_weight=list_weights),
                    expected, context + " column List fit_transform")
            if list_weights:
                ref borrowed = list_weights.value()
                compare(model.fit(rows, y, sample_weight=borrowed).predict(rows),
                        expected, context + " borrowed column List fit")
                compare(model.fit_transform(rows, y, sample_weight=borrowed),
                        expected, context + " borrowed column List fit_transform")
        elif kind == "labeled_output":
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var query = vector[dtype](String(fields[4]))
            var column = array(x, [len(x), 1])
            var target = array(y, [len(y)])
            var queries = array(query, [len(query)])
            var weights: Optional[NDArray[dtype]] = None
            if String(fields[3]) != "-":
                var values = vector[dtype](String(fields[3]))
                weights = array(values, [len(values)])
            var model = IsotonicRegression[dtype](out_of_bounds=String(fields[5]))
            with assert_raises(contains="NotFittedError"):
                _ = model.transform_table(queries)
            var fitted = model.fit_transform_table(column, target, sample_weight=weights)
            var transformed = model.transform_table(queries)
            var name = String(fields[6])
            compare_table(fitted, name, vector[dtype](String(fields[7])), context + " fit")
            compare_table(transformed, name, vector[dtype](String(fields[8])), context + " inference")
            comptime Table = IsotonicRegression[dtype].LabeledOutput
            _ = model.set_output(transform="table")
            var selected_fit = model.fit_transform_output(column, target, sample_weight=weights)
            var selected_transform = model.transform_output(queries)
            assert_true(selected_fit.isa[Table](), context)
            assert_true(selected_transform.isa[Table](), context)
            compare_table(selected_fit[Table], name, vector[dtype](String(fields[7])), context + " selected fit")
            compare_table(selected_transform[Table], name, vector[dtype](String(fields[8])), context + " selected transform")
            var list_weights = optional_vector[dtype](String(fields[3]))
            var train_rows = column_list(x)
            var query_rows = column_list(query)
            var expected_fit = vector[dtype](String(fields[7]))
            var expected_query = vector[dtype](String(fields[8]))
            var flat_table = model.fit_transform_table(x, y, sample_weight=list_weights)
            var column_table = model.fit_transform_table(train_rows, y, sample_weight=list_weights)
            compare_table(flat_table, name, expected_fit, context + " flat List fit")
            compare_table(column_table, name, expected_fit, context + " column List fit")
            compare_table(model.transform_table(query), name, expected_query, context + " flat List transform")
            compare_table(model.transform_table(query_rows), name, expected_query, context + " column List transform")
            var flat_fit = model.fit_transform_output(x, y, sample_weight=list_weights)
            var column_fit = model.fit_transform_output(train_rows, y, sample_weight=list_weights)
            var flat_result = model.transform_output(query)
            var column_result = model.transform_output(query_rows)
            compare_table(flat_fit[Table], name, expected_fit, context + " selected flat List fit")
            compare_table(column_fit[Table], name, expected_fit, context + " selected column List fit")
            compare_table(flat_result[Table], name, expected_query, context + " selected flat List transform")
            compare_table(column_result[Table], name, expected_query, context + " selected column List transform")
            if weights:
                ref dense_weights = weights.value()
                var dense_table = model.fit_transform_table(column, target, sample_weight=dense_weights)
                compare_table(dense_table, name, expected_fit, context + " borrowed dense weights")
            if list_weights:
                ref borrowed = list_weights.value()
                var flat_weighted = model.fit_transform_table(x, y, sample_weight=borrowed)
                var column_weighted = model.fit_transform_table(train_rows, y, sample_weight=borrowed)
                compare_table(flat_weighted, name, expected_fit, context + " borrowed flat List weights")
                compare_table(column_weighted, name, expected_fit, context + " borrowed column List weights")
                var flat_selected = model.fit_transform_output(x, y, sample_weight=borrowed)
                var column_selected = model.fit_transform_output(train_rows, y, sample_weight=borrowed)
                compare_table(flat_selected[Table], name, expected_fit, context + " borrowed selected flat List weights")
                compare_table(column_selected[Table], name, expected_fit, context + " borrowed selected column List weights")
        elif kind == "labeled_pipeline":
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var query = vector[dtype](String(fields[3]))
            var X = array(x, [len(x), 1])
            var target = array(y, [len(y)])
            var queries = array(query, [len(query), 1])
            var pipe = make_pipeline(
                StandardScaler[dtype](),
                IsotonicRegression[dtype](out_of_bounds=String(fields[4])),
            )
            with assert_raises(contains="NotFittedError"):
                _ = pipe.transform_table(queries)
            with assert_raises(contains="requires y"):
                _ = pipe.fit_transform_table(X)
            var fitted = pipe.fit_transform_table(X, target^)
            var transformed = pipe.transform_table(queries)
            var name = String(fields[5])
            compare_table(fitted, name, vector[dtype](String(fields[6])), context + " fit")
            compare_table(transformed, name, vector[dtype](String(fields[7])), context + " inference")
        elif kind == "pipeline":
            var x = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var query = vector[dtype](String(fields[3]))
            var pipe = make_pipeline(
                StandardScaler[dtype](),
                IsotonicRegression[dtype](out_of_bounds="clip"),
            )
            _ = pipe.fit(array(x, [len(x), 1]), array(y, [len(y)]))
            var queries = array(query, [len(query), 1])
            var predictions = pipe.predict(queries)
            assert_equal(predictions.ndim, 1)
            compare(predictions.tolist(), vector[dtype](String(fields[4])), context)
            var target = vector[dtype](String(fields[5]))
            var weights = vector[dtype](String(fields[6]))
            var weight_array = array(weights, [len(weights)])
            var score = pipe.score(
                queries, array(target, [len(target)]),
                sample_weight=weight_array.copy(),
            )
            var expected_score = vector[DType.float64](String(fields[7]))
            var tolerance = 2e-6 if dtype == DType.float32 else 2e-12
            compare([score], expected_score, context + " R2", tolerance)
            var column_target = array(target, [len(target), 1])
            var direct = IsotonicRegression[dtype](out_of_bounds="clip")
            _ = direct.fit(array(x, [len(x)]), array(y, [len(y)]))
            var column_scores = [
                pipe.score(queries, column_target, sample_weight=weight_array.copy()),
                pipe.score(queries, column_target),
                direct.score(queries, column_target, sample_weight=weight_array),
                direct.score(queries, column_target),
            ]
            for i in range(len(column_scores)):
                var expected = vector[DType.float64](String(fields[8 + i]))
                compare([column_scores[i]], expected, context + " column target R2", tolerance)
        else:
            var X = vector[dtype](String(fields[1]))
            var y = vector[dtype](String(fields[2]))
            var direction = Increasing(fields[6] == "true")
            if fields[6] == "auto":
                direction = Increasing(String("auto"))
            var model = IsotonicRegression[dtype](
                y_min=optional_number(String(fields[4])),
                y_max=optional_number(String(fields[5])),
                increasing=direction^,
                out_of_bounds=String(fields[7]),
            )
            var x_array = array(X, [len(X), 1])
            var target = array(y, [len(y)])
            if fields[3] == "-":
                _ = model.fit(x_array, target)
            else:
                var weights = vector[dtype](String(fields[3]))
                _ = model.fit(x_array, target, sample_weight=array(weights, [len(weights)]))
            if kind == "serialization":
                comptime Schema = IsotonicRegressionSchema[dtype]
                _ = model.set_params(out_of_bounds=String(fields[14]))
                var wire = dumps(Schema.encode(model))
                model = Schema.decode(loads(wire))
            compare(
                model.X_thresholds_,
                vector[dtype](String(fields[8])),
                context + " X thresholds",
                0.0,
            )
            compare(
                model.y_thresholds_,
                vector[dtype](String(fields[9])),
                context + " y thresholds",
            )
            var query = vector[dtype](String(fields[10]))
            var query_array = array(query, [len(query)])
            if kind == "serialization" and fields[11] == "-":
                with assert_raises(contains="outside"):
                    _ = model.predict(query_array)
                with assert_raises(contains="outside"):
                    _ = model.transform(query)
            else:
                var predictions = model.predict(query_array)
                assert_equal(predictions.ndim, 1)
                compare(
                    predictions.tolist(),
                    vector[dtype](String(fields[11])),
                    context + " predict",
                )
                compare(
                    model.transform(query),
                    vector[dtype](String(fields[11])),
                    context + " transform",
                )
            if model.increasing_ != (fields[12] == "true"):
                raise Error(context + ": fitted direction mismatch")
            compare(
                [model.X_min_, model.X_max_],
                vector[dtype](String(fields[13])),
                context + " domain",
                0.0,
            )
            if kind == "score":
                var score_target = vector[dtype](String(fields[14]))
                var score_weights = optional_vector[dtype](String(fields[15]))
                var dense_weights: Optional[NDArray[dtype]] = None
                if score_weights:
                    ref values = score_weights.value()
                    dense_weights = array(values, [len(values)])
                var score = model.score(
                    query_array,
                    array(score_target, [len(score_target)]),
                    dense_weights,
                )
                var expected_score = vector[DType.float64](String(fields[16]))
                var tolerance = 2e-6 if dtype == DType.float32 else 2e-12
                compare([score], expected_score, context + " NDArray R2", tolerance)
                var list_score = model.score(query, score_target, score_weights)
                compare([list_score], expected_score, context + " List R2", tolerance)
                if score_weights:
                    ref weights = score_weights.value()
                    var columns = List[List[Scalar[dtype]]](capacity=len(query))
                    for value in query:
                        columns.append([value])
                    var borrowed_list_score = model.score(query, score_target, weights)
                    var borrowed_column_score = model.score(columns, score_target, weights)
                    compare(
                        [borrowed_list_score, borrowed_column_score],
                        [expected_score[0], expected_score[0]],
                        context + " borrowed List weights R2", tolerance,
                    )
        count += 1
    print("Reference parity checks passed:", count, "cases; dtype", dtype)


def main() raises:
    var args = argv()
    if len(args) > 2 and args[2] == "float32":
        run_cases[DType.float32]()
    else:
        run_cases[DType.float64]()
