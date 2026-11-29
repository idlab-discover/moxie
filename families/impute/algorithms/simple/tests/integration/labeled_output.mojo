import numojo as nm
from moxie.base import LabeledTransformer, clone
from moxie.compose import ColumnTable
from moxie.impute import IntegerSimpleImputer, SimpleImputer
from std.testing import assert_equal, assert_false, assert_raises


def fit_table[E: LabeledTransformer](
    mut model: E, X: E.Input,
) raises -> E.LabeledOutput where conforms_to(E.Target, Deinitable):
    return model.fit_transform_table(X)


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


def main() raises:
    comptime assert not conforms_to(IntegerSimpleImputer[DType.int64], LabeledTransformer)
    check[DType.float32]()
    check[DType.float64]()
