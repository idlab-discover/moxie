"""Public exports and fluent contracts, also compiled outside the repository."""
from numojo import NDArray, NDArrayStrides, Shape, array, zeros
from std.math import isnan
from std.testing import assert_equal, assert_false, assert_true, assert_raises
from moxie.base import RegressorMixin, WeightedSupervisedEstimator, clone, get_tags
from moxie.isotonic import IsotonicRegression, isotonic_regression, check_increasing


def generic[E: RegressorMixin & WeightedSupervisedEstimator](
    mut model: E, params: E.Params, X: E.Input, y: E.Target, weights: E.SampleWeight,
) raises -> E.Prediction:
    return model.set_params(params).fit(X, y, sample_weight=weights).predict(X)


def exercise[dtype: DType]() raises:
    var x: List[Scalar[dtype]] = [0, 1, 2]
    var y: List[Scalar[dtype]] = [3, 1, 2]
    var weights: List[Scalar[dtype]] = [1, 1, 1]
    var model = IsotonicRegression[dtype]()
    var tags = get_tags(model)
    assert_true(tags.input_tags.one_d_array)
    assert_false(tags.input_tags.two_d_array)
    assert_false(tags._skip_test)
    tags.input_tags.one_d_array = False
    tags._skip_test = True
    var expected: List[Scalar[dtype]] = [2, 2, 2]
    var fitted: List[Scalar[dtype]] = isotonic_regression(y)
    assert_equal(fitted, expected)
    var helper_target: List[Scalar[dtype]] = [0, 2]
    var helper_weights: List[Scalar[dtype]] = [1, 3]
    var decreasing_fit: List[Scalar[dtype]] = [1.5, 1.5]
    assert_equal(
        isotonic_regression(helper_target, sample_weight=helper_weights, increasing=False),
        decreasing_fit,
    )
    var unchanged_weights: List[Scalar[dtype]] = [1, 3]
    assert_equal(helper_weights, unchanged_weights)
    assert_true(check_increasing(x, x))
    var params = model.get_params()
    params.out_of_bounds = "clip"
    var predictions = generic(
        model, params, array(x, [3, 1]), array(y, [3]), array(weights, [3]),
    )
    assert_equal(predictions.ndim, 1)
    assert_equal(predictions.tolist(), expected)
    assert_equal(model.set_params(out_of_bounds=String("clip")).fit(x, y).predict(x), expected)
    var columns: List[List[Scalar[dtype]]] = [[0], [1], [2]]
    assert_equal(model.fit(columns, y, sample_weight=weights).predict(columns), expected)
    assert_equal(model.fit_transform(columns, y, sample_weight=weights), expected)
    assert_equal(model.fit_transform(x, y), expected)
    assert_equal(model.fit_transform(x, y, sample_weight=None), expected)
    var original_weights: List[Scalar[dtype]] = [1, 1, 1]
    var original_y: List[Scalar[dtype]] = [3, 1, 2]
    assert_equal(weights, original_weights)
    assert_equal(y, original_y)
    var short_weights: List[Scalar[dtype]] = [1, 1]
    var invalid_weights: Optional[List[Scalar[dtype]]] = short_weights^
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: ["):
        _ = model.fit(x, y, sample_weight=invalid_weights)
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: ["):
        _ = model.fit_transform(columns, y, sample_weight=invalid_weights)
    assert_equal(model.predict(x), expected)
    var copied = model.copy()
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_true(get_tags(model).input_tags.one_d_array)
    assert_false(get_tags(model)._skip_test)
    assert_true(get_tags(copied).input_tags.one_d_array)
    assert_true(get_tags(fresh).input_tags.one_d_array)
    with assert_raises():
        _ = model.fit(x, List[Scalar[dtype]]())
    assert_equal(model.predict(x), expected)
    _ = model.fit(x, x)
    assert_equal(copied.predict(x), expected)
    var score_target: List[Scalar[dtype]] = [0, 1, 10]
    var score_weights: List[Scalar[dtype]] = [1, 1, 0]
    assert_equal(model.score(x, score_target, sample_weight=score_weights), 1.0)
    assert_equal(model.score(columns, score_target, sample_weight=score_weights), 1.0)
    assert_equal(score_weights, [1, 1, 0])
    assert_equal(model.score(columns, x, sample_weight=None), 1.0)
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: ["):
        _ = model.score(x, score_target, sample_weight=invalid_weights)
    var zero_weights: List[Scalar[dtype]] = [0, 0, 0]
    with assert_raises(contains="must not sum to zero"):
        _ = model.score(columns, score_target, sample_weight=zero_weights)
    assert_equal(model.predict(x), x)
    var retained: List[Scalar[dtype]] = copied.X_thresholds_.copy()
    var endpoints: List[Scalar[dtype]] = [0, 2]
    assert_equal(retained, endpoints)


def exercise_views[dtype: DType]() raises:
    var buffer: List[Scalar[dtype]] = [99, 0, 99, 1, 99, 2]
    var backing = array(buffer, [6])
    var X = backing.view_with_layout(Shape(3, 1), NDArrayStrides(-2, 1), 5)
    var y = backing.view_with_layout(Shape(3), NDArrayStrides(2), 1)
    var weight_data: List[Scalar[dtype]] = [-1, 1, -1, 2, -1, 1]
    var weight_buffer = array(weight_data, [6])
    var weights = weight_buffer.view_with_layout(Shape(3), NDArrayStrides(-2), 5)
    var expected: List[Scalar[dtype]] = [1, 1, 1]
    var model = IsotonicRegression[dtype]()
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(X)
    with assert_raises(contains="requires y"):
        _ = model.fit_transform(X)
    assert_equal(model.fit_transform(X, y, sample_weight=weights).tolist(), expected)
    assert_equal(model.transform(X).tolist(), expected)
    assert_equal(model.f_(X).tolist(), expected)
    assert_equal(model.fit_transform(X, y).tolist(), expected)
    var index_values: List[Scalar[dtype]] = [2, 1, 0]
    var target = array(index_values, [3])
    var optional_weights: Optional[NDArray[dtype]] = weights.view()
    _ = model.fit(X, target, sample_weight=optional_weights)
    assert_equal(model.predict(X).tolist(), index_values)
    assert_equal(model.fit_transform(X, target, sample_weight=optional_weights).tolist(), index_values)
    assert_equal(model.fit(X, target, sample_weight=None).predict(X).tolist(), index_values)
    assert_equal(model.fit_transform(X, target, sample_weight=None).tolist(), index_values)
    var invalid_weights: Optional[NDArray[dtype]] = zeros[dtype](Shape(2))
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: ["):
        _ = model.fit_transform(X, target, sample_weight=invalid_weights)
    assert_equal(model.score(X, target, sample_weight=weights), 1.0)
    var score_target = backing.view_with_layout(Shape(3, 1), NDArrayStrides(-2, 1), 5)
    assert_equal(model.score(X, score_target), 1.0)
    assert_equal(model.score(X, score_target, sample_weight=weights), 1.0)
    with assert_raises(contains="y should be a 1d array or 2d array with 1 output"):
        _ = model.score(X, zeros[dtype](Shape(3, 2)))
    with assert_raises(contains="y should be a 1d array or 2d array with 1 output"):
        _ = model.score(X, zeros[dtype](Shape(3, 1, 1)))
    with assert_raises(contains="inconsistent numbers of samples"):
        _ = model.score(X, zeros[dtype](Shape(2, 1)))
    with assert_raises(contains="sample_weight should be a 1d array"):
        _ = model.score(X, score_target, sample_weight=score_target)
    with assert_raises(contains="1 feature"):
        _ = model.fit(zeros[dtype](Shape(3, 2)), target)
    with assert_raises(contains="y should be a 1d array"):
        _ = model.fit(X, array(index_values, [3, 1]))
    with assert_raises(contains="sample_weight should be a 1d array"):
        _ = model.fit(X, target, sample_weight=array(index_values, [3, 1]))
    with assert_raises(contains="at least one sample"):
        _ = model.predict(zeros[dtype](Shape(0)))
    assert_equal(backing.tolist(), buffer)
    assert_equal(weight_buffer.tolist(), weight_data)
    assert_equal(model.predict(X).tolist(), index_values)
    backing.unsafe_set(1, 99)
    assert_equal(model.predict(target).tolist(), index_values)


def exercise_metadata() raises:
    var model = IsotonicRegression()
    var X: List[Float64] = [0, 1, 2]
    var y: List[Float64] = [3, 1, 2]
    var weights: List[Float64] = [0, 1, 1]
    assert_true(model.get_metadata_routing().fit.value().isa[NoneType]())
    assert_true(model.get_metadata_routing().score.value().isa[NoneType]())
    _ = model.set_fit_request(sample_weight=False).set_score_request(sample_weight="score_weights")
    _ = model.set_fit_request().fit(X, y, sample_weight=weights)
    assert_equal(model.X_min_, 1.0)
    var query: List[Float64] = [1, 2]
    var target: List[Float64] = [1, 3]
    var score_weights: List[Float64] = [1, 0]
    assert_equal(model.score(query, target, sample_weight=score_weights), 1.0)
    var copied = model.copy()
    var cloned = clone(model)
    assert_false(cloned.__sklearn_is_fitted__())
    var snapshot = model.get_metadata_routing()
    assert_false(snapshot.fit.value()[Bool])
    with assert_raises(contains="metadata alias must be an ASCII identifier"):
        _ = model.set_score_request(sample_weight="invalid-weight")
    assert_equal(model.get_metadata_routing().score.requested_name().or_else(""), "score_weights")
    var metadata = Dict[String, List[Float64]]()
    metadata["score_weights"] = score_weights.copy()
    var routed = snapshot.score.route(metadata)
    metadata["score_weights"][0] = 0.0
    assert_equal(routed^.or_else([]), score_weights)
    snapshot.score.set(False)
    _ = model.set_fit_request(sample_weight=None).set_score_request(sample_weight=True)
    assert_true(model.get_metadata_routing().fit.value().isa[NoneType]())
    assert_equal(copied.get_metadata_routing().score.requested_name().or_else(""), "score_weights")
    assert_equal(cloned.get_metadata_routing().score.requested_name().or_else(""), "score_weights")


def exercise_dense_helpers[dtype: DType]() raises:
    var buffer: List[Scalar[dtype]] = [0, 99, 1, 99, 2, 99]
    var backing = array(buffer, [6])
    var ascending = backing.view_with_layout(Shape(3), NDArrayStrides(2), 0)
    var descending = backing.view_with_layout(Shape(3), NDArrayStrides(-2), 4)
    assert_true(check_increasing(ascending, ascending))
    assert_false(check_increasing(ascending, descending))
    var weight_data: List[Scalar[dtype]] = [1, -1, 1, -1, 2]
    var weight_backing = array(weight_data, [5])
    var weights = weight_backing.view_with_layout(Shape(3), NDArrayStrides(-2), 4)
    var fitted = isotonic_regression(descending, sample_weight=weights)
    var expected: List[Scalar[dtype]] = [1.25, 1.25, 1.25]
    assert_equal(fitted.ndim, 1)
    assert_equal(fitted.tolist(), expected)
    fitted.unsafe_set(0, 42)
    assert_equal(backing.tolist(), buffer)
    assert_equal(weight_backing.tolist(), weight_data)

    var column = backing.view_with_layout(Shape(3, 1), NDArrayStrides(2, 1), 0)
    var reversed_column = backing.view_with_layout(
        Shape(3, 1), NDArrayStrides(-2, 1), 4,
    )
    assert_true(check_increasing(column, ascending))
    assert_true(check_increasing(ascending, column))
    assert_false(check_increasing(column, reversed_column))
    assert_equal(backing.tolist(), buffer)
    with assert_raises(contains="x should be a 1d array or 2d array with 1 variable"):
        _ = check_increasing(zeros[dtype](Shape(3, 2)), ascending)
    with assert_raises(contains="y should be a 1d array or 2d array with 1 variable"):
        _ = check_increasing(ascending, zeros[dtype](Shape(3, 1, 1)))
    with assert_raises(contains="y should be a 1d array"):
        _ = isotonic_regression(column)
    with assert_raises(contains="sample_weight should be a 1d array"):
        _ = isotonic_regression(ascending, sample_weight=column)
    var empty = zeros[dtype](Shape(0))
    assert_false(check_increasing(empty, empty))
    with assert_raises(contains="at least one sample"):
        _ = isotonic_regression(empty)
    with assert_raises(contains="ValueError: sample_weight.shape == (0,), expected ("):
        _ = isotonic_regression(ascending, sample_weight=empty)
    with assert_raises(contains="weights must be positive"):
        _ = isotonic_regression(ascending, sample_weight=ascending)
    var negative_infinite: List[Scalar[dtype]] = [1, Scalar[dtype](Float64("-inf")), 1]
    with assert_raises(contains="weights must be positive"):
        _ = isotonic_regression(ascending, sample_weight=array(negative_infinite, [3]))

    var model = IsotonicRegression[dtype]()
    _ = model.fit(ascending, ascending)
    for value in [Scalar[dtype](Float64("nan")), Scalar[dtype](Float64("inf"))]:
        var nonfinite: List[Scalar[dtype]] = [1, value, 1]
        var invalid_weights = array(nonfinite, [3])
        with assert_raises(contains="sample_weight must contain only finite"):
            _ = model.fit(ascending, descending, sample_weight=invalid_weights)
        with assert_raises(contains="sample_weight must contain only finite"):
            _ = model.score(ascending, ascending, sample_weight=invalid_weights)
    assert_equal(model.predict(ascending).tolist(), ascending.tolist())


def exercise_output[dtype: DType]() raises:
    var model = IsotonicRegression[dtype]()
    var x: List[Scalar[dtype]] = [0, 1, 2]
    var y: List[Scalar[dtype]] = [1, 2, 4]
    _ = model.set_output()
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(x)
    assert_equal(model.set_output(transform="default").fit_transform(x, y.copy()), y)
    _ = model.set_output(transform="table")
    for mode in ["pandas", "polars", "invalid"]:
        with assert_raises(contains="must be 'default' or 'table'"):
            _ = model.set_output(transform=mode)
    assert_equal(model.set_output(transform=None).transform(x), y)
    assert_equal(model.predict(x), y)
    var backing: List[Scalar[dtype]] = [0, 99, 1, 99, 2]
    var base = array(backing, [len(backing)])
    var queries = base.view_with_layout(Shape(3), NDArrayStrides(-2), 4)
    comptime Dense = IsotonicRegression[dtype].Transformed
    comptime Table = IsotonicRegression[dtype].LabeledOutput
    var cloned = clone(model)
    var copied = model.copy()
    with assert_raises(contains="NotFittedError"):
        _ = cloned.transform_output(queries)
    with assert_raises(contains="requires y"):
        _ = cloned.fit_transform_output(queries)
    var weight_values: List[Scalar[dtype]] = [1, 2, 3]
    var weights = array(weight_values, [3])
    var fitted = cloned.fit_transform_output(
        array(x, [3, 1]), array(y, [3]), sample_weight=weights,
    )
    assert_true(fitted.isa[Table]())
    assert_equal(fitted[Table].values().tolist(), y)
    assert_equal(weights.tolist(), weight_values)
    var expected: List[Scalar[dtype]] = [4, 2, 1]
    var selected = model.set_output(transform=None).transform_output(queries)
    assert_true(selected.isa[Table]())
    assert_equal(selected[Table].values().tolist(), expected)
    assert_equal(model.transform(queries).tolist(), expected)
    assert_equal(model.predict(queries).tolist(), expected)
    var positional = model.set_output(transform="default").transform_output(queries)
    assert_true(positional.isa[Dense]())
    assert_equal(positional[Dense].tolist(), expected)
    assert_true(copied.transform_output(queries).isa[Table]())
    with assert_raises(contains="requires y"):
        _ = model.fit_transform_table(queries)
    var table = model.transform_table(queries)
    var training = model.fit_transform_table(array(x, [3, 1]), array(y, [3]))
    assert_equal(training.values().tolist(), y)
    var rows: List[List[Scalar[dtype]]] = [[2], [1], [0]]
    var empty_query = List[Scalar[dtype]]()
    var invalid_rows: List[List[Scalar[dtype]]] = [[0, 1]]
    var empty_row: List[List[Scalar[dtype]]] = [[]]
    var fresh = clone(model)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.transform_output(rows)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.transform_table(x)
    with assert_raises(contains="at least one sample"):
        _ = model.transform_output(empty_query)
    with assert_raises(contains="1 feature"):
        _ = model.transform_table(invalid_rows)
    with assert_raises(contains="1 feature"):
        _ = model.fit_transform_output(empty_row, y)
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: ["):
        _ = model.fit_transform_output(rows, y, sample_weight=empty_query)
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: ["):
        _ = model.fit_transform_table(rows, y, sample_weight=empty_query^)
    var list_table = model.transform_table(rows)
    var weighted_y: List[Scalar[dtype]] = [4, 1, 3]
    var weighted_expected: List[Scalar[dtype]] = [2, 2, 3]
    var default_fit = model.fit_transform_output(x, weighted_y, sample_weight=weight_values)
    assert_true(default_fit.isa[Dense]())
    assert_equal(default_fit[Dense].shape.tolist(), [3])
    assert_equal(default_fit[Dense].tolist(), weighted_expected)
    assert_equal(weight_values, [1, 2, 3])
    _ = model.fit(x, x)
    assert_equal(table.values().tolist(), expected)
    assert_equal(selected[Table].values().tolist(), expected)
    assert_equal(list_table.values().tolist(), expected)


def exercise_interpolator_shape[dtype: DType]() raises:
    var model = IsotonicRegression[dtype](out_of_bounds="clip")
    var x: List[Scalar[dtype]] = [0, 2]
    var y: List[Scalar[dtype]] = [1, 5]
    var buffer: List[Scalar[dtype]] = [0, 99, 1, 99, 2, 99, 3]
    var backing = array(buffer, [7])
    var queries = backing.view_with_layout(Shape(2, 2), NDArrayStrides(-4, 2), 4)
    with assert_raises(contains="NotFittedError"):
        _ = model.f_(queries)
    _ = model.fit(x, y)
    var prediction = model.f_(queries)
    assert_equal(prediction.shape.tolist(), [2, 2])
    assert_equal(prediction.item(0, 0), 5)
    assert_true(isnan(prediction.item(0, 1)))
    assert_equal(prediction.item(1, 0), 1)
    assert_equal(prediction.item(1, 1), 3)
    assert_equal(backing.tolist(), buffer)
    backing.unsafe_set(0, 2)
    assert_equal(prediction.item(1, 0), 1)
    with assert_raises(contains="1 feature"):
        _ = model.predict(queries)
    var single: List[Scalar[dtype]] = [0]
    _ = model.fit(single, single)
    var column = array(x, [2, 1])
    with assert_raises(contains="single-knot interpolator requires a 1d query"):
        _ = model.f_(column)
    var transformed = model.transform(column)
    assert_equal(transformed.shape.tolist(), [2])
    var constant: List[Scalar[dtype]] = [0, 0]
    assert_equal(transformed.tolist(), constant)


def main() raises:
    exercise[DType.float32]()
    exercise[DType.float64]()
    exercise_views[DType.float32]()
    exercise_views[DType.float64]()
    exercise_dense_helpers[DType.float32]()
    exercise_dense_helpers[DType.float64]()
    exercise_output[DType.float32]()
    exercise_output[DType.float64]()
    exercise_interpolator_shape[DType.float32]()
    exercise_interpolator_shape[DType.float64]()
    exercise_metadata()
    print("PASS: isotonic public exports, fluent contracts, metadata requests, output and dtypes")
