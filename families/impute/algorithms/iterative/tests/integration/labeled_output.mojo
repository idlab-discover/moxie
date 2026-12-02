import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.base import ConfigurableTransformOutput, LabeledTransformer, clone
from moxie.compose import ColumnTable
from moxie.impute import IterativeImputer
from moxie.impute._plumbing import MissingValue


def fit_table[E: LabeledTransformer](
    mut model: E, X: E.Input,
) raises -> E.LabeledOutput where conforms_to(E.Target, Deinitable):
    return model.fit_transform_table(X)


def fit_selected[E: ConfigurableTransformOutput](
    mut model: E, X: E.Input, y: Optional[E.Target],
) raises -> E.TransformOutput:
    return model.fit_transform_output(X, y)


def emit_values[dtype: DType](values: nm.NDArray[dtype], names: List[String]) raises:
    print(values.shape[0], values.shape[1], String(dtype))
    for name in names:
        print(name)
    for i in range(values.size):
        print(Float64(values.unsafe_get(i)))


def emit[dtype: DType](table: ColumnTable[dtype]) raises:
    emit_values(table.values(), table.schema().names)


def check[dtype: DType]() raises:
    var nan = Float64("nan").cast[dtype]()
    var X = nm.array[dtype](
        [1, nan, 2, 2, nan, nan, 3, nan, 6, 4, nan, 7, 5, nan, 11], [5, 3],
    )
    var query = nm.array[dtype]([2, 3, nan, 4, nan, nan], [2, 3])
    var names: List[String] = ["age", "empty", "count"]
    var training = ColumnTable(X, names)
    var named_query = ColumnTable(query, names)
    var model = IterativeImputer[dtype](
        random_state=17, max_iter=2, sample_posterior=True, add_indicator=True,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_table(named_query)
    var fitted = model.fit_transform_table(training)
    emit(fitted)
    assert_equal(model.get_feature_names_out()[0], "age")
    assert_equal(training.values().unsafe_get(0), 1)

    var reordered = ColumnTable(query, [String("empty"), String("age"), String("count")])
    with assert_raises():
        _ = model.transform_table(reordered)
    var mixed = named_query.copy()
    mixed.add_strings("label", [String("a"), String("b")])
    with assert_raises(contains="requires numeric storage"):
        _ = model.fit_transform_table(mixed)
    emit(model.transform_table(named_query))
    emit(model.transform_table(query))

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    emit(fit_table(fresh, X))
    assert_false(Bool(fresh.feature_names_in_))
    emit(fresh.transform_table(named_query))

    var plain = clone(model)
    var dense = plain.fit_transform(X)
    ref labeled = fitted.values()
    for i in range(dense.size):
        assert_equal(labeled.unsafe_get(i), dense.unsafe_get(i))

    var empty = IterativeImputer[dtype](max_iter=0)
    emit(empty.fit_transform_table(nm.full[dtype](nm.Shape(2, 1), nan)))

    var collision = IterativeImputer[dtype](max_iter=0, add_indicator=True)
    var collision_input = ColumnTable(
        X, [String("missingindicator_count"), String("empty"), String("count")],
    )
    assert_equal(collision.fit_transform(collision_input).shape[1], 4)
    assert_equal(collision.transform(collision_input).shape[1], 4)
    with assert_raises(contains="native column names must be unique"):
        _ = collision.transform_table(X)

    var named = clone(model)
    with assert_raises(contains="NotFittedError"):
        _ = named.transform(named_query)
    emit_values(named.fit_transform(training), named.get_feature_names_out())
    assert_equal(named.feature_names_in_.value(), names)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = named.transform(reordered)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names unseen at fit time:\n- label\n"):
        _ = named.transform(mixed)
    with assert_raises(contains="requires numeric storage"):
        _ = named.fit(mixed)
    assert_equal(named.feature_names_in_.value(), names)
    emit_values(named.transform(named_query), named.get_feature_names_out())

    var fitted_only = clone(model)
    var replay = fitted_only.fit(training).transform(named_query)
    emit_values(replay, fitted_only.get_feature_names_out())
    _ = fitted_only.fit(X)
    assert_false(Bool(fitted_only.feature_names_in_))
    assert_equal(fitted_only.transform(reordered).shape[1], 4)


def check_selected_output[dtype: DType]() raises:
    comptime Array = nm.NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var nan = Float64("nan").cast[dtype]()
    var X = nm.array[dtype]([1, 3, 2, nan, 3, 7], [3, 2])
    var training = Table(X, [String("age"), String("count")])
    var reordered = Table(X, [String("count"), String("age")])
    var model = IterativeImputer[dtype](max_iter=0, add_indicator=True)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_output(training)

    var dense = fit_selected(model, X, None)
    assert_true(dense.isa[Array]())
    emit_values(dense[Array], model.get_feature_names_out())

    var table = model.set_output(transform="table").set_output().transform_output(X)
    assert_true(table.isa[Table]())
    emit(table[Table])
    with assert_raises(contains="ValueError"):
        _ = model.set_output(transform="pandas")
    var named = model.fit_transform_output(training)
    assert_true(named.isa[Table]())
    emit(named[Table])
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.transform_output(reordered)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_true(fresh.set_params(max_iter=1).fit_transform_output(training).isa[Table]())
    var replay = model.set_output(transform="default").transform_output(training)
    assert_true(replay.isa[Array]())
    emit_values(replay[Array], model.get_feature_names_out())
    assert_equal(model.transform_table(training).schema().names, named[Table].schema().names)
    assert_true(fresh.transform_output(training).isa[Table]())


def check_numeric_table[dtype: DType]() raises:
    var nan = Float64("nan")
    # Store the matrix column after an inserted Int64 column in schema order.
    var training = ColumnTable(
        nm.array[dtype]([2, nan.cast[dtype](), 6, 7, 11], [5, 1]), [String("count")],
    )
    var age = nm.array[DType.int64]([5, 4, 3, 2, 1], [5])
    training.add_numeric(
        "age", age.view_with_layout(nm.Shape(5), nm.Strides(-1), 4), position=0,
    )
    training.add_numeric("flag", nm.array[DType.bool]([True, False, True, False, True], [5]))
    training.add_numeric("empty", nm.full[DType.float64](nm.Shape(5), nan), position=1)

    var query = ColumnTable(nm.zeros[dtype](nm.Shape(2, 0)), List[String]())
    query.add_numeric("age", nm.array[DType.int64]([2, 4], [2]))
    query.add_numeric("empty", nm.array[DType.float32]([3, nan.cast[DType.float32]()], [2]))
    query.add_numeric("count", nm.full[DType.float64](nm.Shape(2), nan))
    query.add_numeric("flag", nm.array[DType.bool]([False, True], [2]))

    var model = IterativeImputer[dtype](
        random_state=17, max_iter=2, sample_posterior=True, add_indicator=True,
    )
    _ = model.set_output(transform="table")
    var selected = model.fit_transform_output(training)
    emit(selected[ColumnTable[dtype]])
    assert_equal(model.n_features_in_, 4)
    assert_equal(model.feature_names_in_.value(), training.schema().names)
    var reordered = ColumnTable(nm.zeros[dtype](nm.Shape(2, 0)), List[String]())
    reordered.add_numeric("flag", nm.array[DType.bool]([False, True], [2]))
    reordered.add_numeric("age", nm.array[DType.int64]([2, 4], [2]))
    reordered.add_numeric("empty", nm.array[DType.float32]([3, 0], [2]))
    reordered.add_numeric("count", nm.full[DType.float64](nm.Shape(2), nan))
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.transform(reordered)
    var replay = model.transform_output(query)
    emit(replay[ColumnTable[dtype]])


def check_integer() raises:
    var X = nm.array[DType.int32]([1, 2, 2, 0, 3, 6, 4, 7, 5, 11], [5, 2])
    var backing = nm.array[DType.uint16]([4, 0, 2, 0], [2, 2])
    var query = backing.view_with_layout(nm.Shape(2, 2), nm.Strides(-2, 1), 2)
    var model = IterativeImputer(
        missing_values=MissingValue[DType.float64](0), random_state=17,
        max_iter=2, sample_posterior=True, add_indicator=True,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_table(query)
    _ = model.set_output(transform="table")
    var selected = model.fit_transform_output(X)
    emit(selected[ColumnTable[DType.float64]])
    assert_false(Bool(model.feature_names_in_))
    var replay = model.transform_output(query)
    emit(replay[ColumnTable[DType.float64]])
    assert_equal(backing.unsafe_get(1), 0)

    var names: List[String] = ["age", "count"]
    model.fit_named(X, names)
    emit(model.transform_table(query))


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_selected_output[DType.float32]()
    check_selected_output[DType.float64]()
    check_numeric_table[DType.float32]()
    check_numeric_table[DType.float64]()
    check_integer()
