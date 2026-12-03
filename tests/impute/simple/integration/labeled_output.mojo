import numojo as nm
from moxie.base import ConfigurableTransformOutput, LabeledTransformer, clone
from moxie.compose import ColumnTable
from moxie.impute import SimpleImputer
from moxie.impute._plumbing import MissingValue
from std.testing import assert_equal, assert_false, assert_raises


def fit_table[E: LabeledTransformer](
    mut model: E, X: E.Input,
) raises -> E.LabeledOutput where conforms_to(E.Target, Deinitable):
    return model.fit_transform_table(X)


def fit_output[E: ConfigurableTransformOutput](
    mut model: E, X: E.Input, mode: String,
) raises -> E.TransformOutput where conforms_to(E.Target, Deinitable):
    return model.set_output(transform=mode).fit_transform_output(X)


def emit[dtype: DType](table: ColumnTable[dtype]) raises:
    ref values = table.values()
    print(values.shape[0], values.shape[1], String(dtype))
    for name in table.schema().names:
        print(name)
    for i in range(values.size):
        print(values.unsafe_get(i))


def check[dtype: DType]() raises where dtype == DType.float32 or dtype == DType.float64:
    var nan = Float64("nan").cast[dtype]()
    var X = nm.array[dtype]([1, nan, nan, 3, nan, 4, 5, nan, 6], [3, 3])
    var names: List[String] = ["age", "empty", "count"]
    var table = ColumnTable(X, names)
    var model = SimpleImputer[dtype](add_indicator=True, copy=False)
    with assert_raises():
        _ = model.transform_table(X)
    var fitted = model.fit_transform_table(table)
    emit(fitted)

    var query = nm.array[dtype]([nan, 9, 2, 7, nan, nan], [2, 3])
    var query_table = ColumnTable(query, names)
    emit(model.transform_table(query_table))
    emit(model.transform_table(query))
    assert_equal(table.values().unsafe_get(0), 1)
    var schema = fitted.schema()
    schema.names[0] = "changed"
    assert_equal(model.get_feature_names_out()[0], "age")
    assert_equal(fitted.schema().names[0], "age")

    var reordered = ColumnTable(query, [String("empty"), String("age"), String("count")])
    with assert_raises():
        _ = model.transform_table(reordered)
    var mixed = ColumnTable(query, names)
    mixed.add_strings("label", [String("a"), String("b")])
    with assert_raises():
        _ = model.fit_transform_table(mixed)
    assert_equal(model.get_feature_names_out()[0], "age")

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    with assert_raises():
        _ = fresh.transform_table(query)
    emit(fit_table(model, X))
    assert_false(Bool(model.feature_names_in_))
    var plain = model.transform(X)
    assert_equal(plain.shape[1], 4)

    var empty = nm.full[dtype](nm.Shape(2, 1), nan)
    var no_indicator = SimpleImputer[dtype]()
    emit(fit_table(no_indicator, empty))
    var collision = SimpleImputer[dtype](add_indicator=True)
    collision.fit_named(query, [String("age"), String("missingindicator_age"), String("count")])
    with assert_raises():
        _ = collision.transform_table(query)


def check_runtime[dtype: DType]() raises where dtype == DType.float32 or dtype == DType.float64:
    comptime Array = nm.NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var nan = Float64("nan").cast[dtype]()
    var X = nm.array[dtype]([1, nan, nan, 3, nan, 4, 5, nan, 6], [3, 3])
    var names: List[String] = ["age", "empty", "count"]
    var table = Table(X, names)
    var model = SimpleImputer[dtype](add_indicator=True, copy=False)
    with assert_raises():
        _ = model.transform_output(X)

    var plain = model.fit_transform_output(table)
    assert_equal(plain[Array].shape[1], 4)
    assert_equal(plain[Array].unsafe_get(1), 5)
    assert_equal(model.get_feature_names_out()[0], "age")
    var reordered = Table(X, [String("empty"), "age", "count"])
    with assert_raises():
        _ = model.transform_output(reordered)

    _ = model.set_output(transform="table")
    var named = model.fit_transform_output(table)
    emit(named[Table])
    _ = model.set_output()
    with assert_raises():
        _ = model.set_output(transform="pandas")
    var query = nm.array[dtype]([nan, 9, 2, 7, nan, nan], [2, 3])
    var replay = model.transform_output(Table(query, names))
    emit(replay[Table])
    var fitted_copy = model.copy()
    assert_equal(fitted_copy.transform_output(query)[Table].schema().names[0], "age")
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var generated = fresh.fit_transform_output(X)
    emit(generated[Table])
    _ = model.set_params(add_indicator=False)
    assert_false(model.__sklearn_is_fitted__())
    var refitted = model.fit_transform_output(X)
    emit(refitted[Table])
    assert_equal(model.transform(X).shape[1], 2)
    var empty = nm.full[dtype](nm.Shape(2, 1), nan)
    var no_indicator = SimpleImputer[dtype]()
    var zero_width = fit_output(no_indicator, empty, "table")
    emit(zero_width[Table])
    _ = model.set_output(transform="default")
    var reset = model.transform_output(query)
    assert_equal(reset[Array].shape[1], 2)
    for i in range(reset[Array].size):
        print(reset[Array].unsafe_get(i))


def check_numeric_columns[dtype: DType]() raises where dtype == DType.float32 or dtype == DType.float64:
    comptime Array = nm.NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var train = Table(nm.array[dtype]([1, 3, 5], [3, 1]), [String("age")])
    train.add_numeric("count", nm.array[DType.int64]([2, -99, 6], [3]), position=0)
    train.add_numeric("mass", nm.array[DType.float64]([-99, 4, 8], [3]))
    train.add_numeric("active", nm.array[DType.bool]([True, False, True], [3]))
    var query = Table(nm.array[dtype]([7, -99], [2, 1]), [String("age")])
    query.add_numeric("count", nm.array[DType.int64]([-99, 10], [2]), position=0)
    query.add_numeric("mass", nm.array[DType.float32]([12, -99], [2]))
    query.add_numeric("active", nm.array[DType.bool]([False, True], [2]))
    var model = SimpleImputer[dtype](missing_values=MissingValue[dtype](-99), add_indicator=True)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(query)
    var fitted = model.fit_transform(train)
    assert_equal(fitted.shape[1], 6)
    assert_equal(fitted.unsafe_get(6), 4)
    assert_equal(model.feature_names_in_.value(), train.schema().names)
    emit(model.fit_transform_table(train))
    _ = model.set_output(transform="table")
    var named = model.fit_transform_output(train)
    emit(named[Table])
    emit(model.fit(train).transform_table(query))
    _ = model.set_output(transform="default")
    var replay = model.transform_output(query)
    ref replay_values = replay[Array]
    print(replay_values.shape[0], replay_values.shape[1], String(dtype))
    for i in range(replay_values.size):
        print(replay_values.unsafe_get(i))

    var reordered = Table(nm.array[dtype]([7, -99], [2, 1]), [String("age")])
    reordered.add_numeric("count", nm.array[DType.int64]([-99, 10], [2]))
    reordered.add_numeric("mass", nm.array[DType.float32]([12, -99], [2]))
    reordered.add_numeric("active", nm.array[DType.bool]([False, True], [2]))
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.transform(reordered)
    var invalid = query.copy()
    invalid.add_strings("label", [String("a"), String("b")])
    with assert_raises(contains="requires numeric storage"):
        _ = model.fit(invalid)
    assert_equal(model.feature_names_in_.value(), train.schema().names)
    assert_equal(model.transform(query).unsafe_get(0), 4)
    _ = model.fit(nm.array[dtype]([1, 2], [2, 1]))
    assert_false(Bool(model.feature_names_in_))


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_runtime[DType.float32]()
    check_runtime[DType.float64]()
    check_numeric_columns[DType.float32]()
    check_numeric_columns[DType.float64]()
