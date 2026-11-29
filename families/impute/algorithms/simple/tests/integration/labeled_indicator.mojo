import numojo as nm
from std.math import nan
from std.testing import assert_equal, assert_raises, assert_true
from moxie._categorical import CategoricalColumn, StringCategories, categorical_column
from moxie.base import ConfigurableTransformOutput, LabeledTransformer, clone
from moxie.compose import ColumnTable
from moxie.impute import MissingIndicator, StringMatrix, StringMissingIndicator
from moxie.impute._plumbing import MissingValue


comptime Table = ColumnTable[DType.float64]
comptime Mask = nm.NDArray[DType.bool]


def emit(table: Table) raises:
    var schema = table.schema()
    var values = table._numeric_input()
    print(table.rows(), len(schema.names))
    for j in range(len(schema.names)):
        print(schema.names[j])
        print(schema.dtypes[j])
    for i in range(values.size):
        print(Int(values.unsafe_get(i)))


def labeled_fit[T: LabeledTransformer](
    mut model: T, X: T.Input,
) raises -> T.LabeledOutput where conforms_to(T.Target, Deinitable):
    return model.fit_transform_table(X)


def emit(mask: Mask) raises:
    print(mask.shape[0], mask.shape[1])
    for i in range(mask.size):
        print(Int(mask.unsafe_get(i)))


def selected_fit[T: ConfigurableTransformOutput](
    mut model: T, X: T.Input,
) raises -> T.TransformOutput where conforms_to(T.Target, Deinitable):
    return model.fit_transform_output(X)


def dense[dtype: DType]() raises where dtype == DType.float32 or dtype == DType.float64:
    var X = nm.zeros[dtype](nm.Shape(3, 3))
    X.unsafe_set(1, nan[dtype]())
    X.unsafe_set(6, nan[dtype]())
    var names: List[String] = ["left", "middle", "right"]
    var train = ColumnTable(X, names)
    var query_values = nm.zeros[dtype](nm.Shape(2, 3))
    query_values.unsafe_set(0, nan[dtype]())
    query_values.unsafe_set(4, nan[dtype]())
    query_values.unsafe_set(5, nan[dtype]())
    var query = ColumnTable(query_values, names)
    var model = MissingIndicator[dtype](error_on_new=False)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_table(query)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_output(query)
    var default_fit = model.fit_transform_output(train)
    emit(default_fit[Mask])
    _ = model.set_output(transform="table")
    var selected_fit = model.fit_transform_output(train)
    emit(selected_fit[Table])
    var selected_query = model.transform_output(query)
    emit(selected_query[Table])
    var selected_array = model.transform_output(query_values)
    emit(selected_array[Table])

    var renamed = ColumnTable(query_values, ["middle", "left", "right"])
    with assert_raises(contains="differ from fitted names"):
        _ = model.transform_table(renamed)
    with assert_raises(contains="differ from fitted names"):
        _ = model.transform_output(renamed)
    with assert_raises(contains="ValueError"):
        _ = model.set_output(transform="pandas")
    _ = model.set_output()
    assert_true(model.transform_output(query).isa[Table]())
    assert_equal(model.transform(query_values).shape, nm.Shape(2, 2))
    _ = model.set_output(transform="default")
    with assert_raises(contains="differ from fitted names"):
        _ = model.transform_output(renamed)
    var default_query = model.transform_output(query)
    emit(default_query[Mask])
    _ = model.set_output(transform="table")
    var fresh = clone(model)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.transform_output(query_values)
    assert_true(fresh.set_params(error_on_new=True).fit_transform_output(train).isa[Table]())

    var strict = MissingIndicator[dtype]()
    _ = strict.fit_transform_table(train)
    with assert_raises(contains="new missing feature"):
        _ = strict.transform_table(query)

    var owned = model.fit_transform_table(X)
    assert_equal(owned._numeric_input().unsafe_get(1), 1.0)
    X.unsafe_set(1, 0)
    assert_equal(owned._numeric_input().unsafe_get(1), 1.0)
    assert_true(default_fit[Mask].unsafe_get(1))
    assert_equal(selected_fit[Table]._numeric_input().unsafe_get(1), 1.0)
    emit(owned)
    var empty = model.fit_transform_output(nm.zeros[dtype](nm.Shape(3, 3)))
    emit(empty[Table])

    model.fit_named(query_values, ["duplicate", "duplicate", "right"])
    with assert_raises(contains="unique"):
        _ = model.transform_table(query_values)


def main() raises:
    dense[DType.float32]()
    dense[DType.float64]()
    var X = nm.zeros[DType.int64](nm.Shape(2, 2))
    X.unsafe_set(0, 9007199254740992)
    X.unsafe_set(1, 9007199254740993)
    var integer = MissingIndicator[DType.int64](
        missing_values=MissingValue[DType.int64](9007199254740993), features="all",
    )
    emit(labeled_fit(integer, X))
    var integer_default = selected_fit(integer, X)
    emit(integer_default[Mask])
    var integer_table = integer.set_output(transform="table").transform_output(X)
    emit(integer_table[Table])

    var cells: List[Optional[String]] = ["a", None, "b", "c", None, "d"]
    var text = StringMatrix(cells, 3, 2)
    for features in ["missing-only", "all"]:
        var indicator = StringMissingIndicator(features=features)
        var default_fit = selected_fit(indicator, text)
        emit(default_fit[Mask])
        _ = indicator.set_output(transform="table")
        var selected_fit = indicator.fit_transform_output(text)
        emit(selected_fit[Table])
        indicator.fit_named(text, ["color", "letter"])
        with assert_raises(contains="ValueError"):
            _ = indicator.set_output(transform="pandas")
        _ = indicator.set_output()
        var named = indicator.transform_output(text)
        emit(named[Table])
        var copied = indicator.copy()
        assert_true(copied.transform_output(text).isa[Table]())
        var fresh = clone(indicator)
        with assert_raises(contains="NotFittedError"):
            _ = fresh.transform_output(text)
        assert_true(fresh.set_params(error_on_new=False).fit_transform_output(text).isa[Table]())
        var default_output = indicator.set_output(transform="default").transform_output(text)
        emit(default_output[Mask])

    var first: List[Optional[String]] = ["a", "b", None]
    var second: List[Optional[String]] = [None, "c", "d"]
    var columns: List[CategoricalColumn[StringCategories]] = [
        categorical_column(first), categorical_column(second),
    ]
    var categorical = MissingIndicator(features="all")
    var categorical_default = categorical.fit_transform_output(columns)
    emit(categorical_default[Mask])
    _ = categorical.set_output(transform="table")
    var categorical_fit = categorical.fit_transform_output(columns)
    emit(categorical_fit[Table])
    categorical.fit_named(columns, ["color", "letter"])
    var categorical_named = categorical.transform_output(columns)
    emit(categorical_named[Table])
