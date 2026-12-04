import numojo as nm
from std.math import nan
from std.testing import assert_equal, assert_raises, assert_true
from moxie.utils._categorical import CategoricalColumn, StringCategories, categorical_column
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
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.transform_table(renamed)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.transform_output(renamed)
    with assert_raises(contains="ValueError"):
        _ = model.set_output(transform="pandas")
    _ = model.set_output()
    assert_true(model.transform_output(query).isa[Table]())
    assert_equal(model.transform(query_values).shape, nm.Shape(2, 2))
    _ = model.set_output(transform="default")
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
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


def numeric_table[dtype: DType](
    query: Bool,
) raises -> ColumnTable[dtype] where dtype == DType.float32 or dtype == DType.float64:
    var table = ColumnTable(nm.zeros[dtype](nm.Shape(3, 0)), [])
    var counts = nm.ones[DType.int64](nm.Shape(6))
    counts.unsafe_set(4 if query else 2, 0)
    var strided = counts.view_with_layout(nm.Shape(3), nm.NDArrayStrides(2), counts.offset)
    table.add_numeric("count", strided)
    var rates = nm.ones[DType.float32](nm.Shape(3))
    rates.unsafe_set(1 if query else 0, 0)
    table.add_numeric("rate", rates)
    var flags = nm.ones[DType.bool](nm.Shape(3))
    flags.unsafe_set(2 if query else 1, False)
    table.add_numeric("active", flags)
    var prices = nm.ones[DType.float64](nm.Shape(3))
    if query:
        prices.unsafe_set(0, 0)
    table.add_numeric("price", prices)
    return table^


def mixed_numeric[dtype: DType]() raises where dtype == DType.float32 or dtype == DType.float64:
    var train = numeric_table[dtype](False)
    var query = numeric_table[dtype](True)
    var model = MissingIndicator[dtype](missing_values=MissingValue[dtype](0), error_on_new=False)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(query)
    emit(model.fit(train).transform(query))
    assert_equal(model.features_, [0, 1, 2])
    assert_equal(model.n_features_in_, 4)
    emit(model.fit_transform(train))
    emit(model.fit_transform_table(train))
    emit(model.transform_table(query))
    var default_output = model.fit_transform_output(train)
    emit(default_output[Mask])
    var labeled_fit = model.set_output(transform="table").fit_transform_output(train)
    emit(labeled_fit[Table])
    var labeled = model.transform_output(query)
    emit(labeled[Table])

    var renamed = ColumnTable(nm.ones[dtype](nm.Shape(3, 4)), ["rate", "count", "active", "price"])
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.transform(renamed)
    var unsupported = ColumnTable(nm.ones[dtype](nm.Shape(3, 3)), ["count", "rate", "active"])
    var price: List[Optional[String]] = ["one", None, "one"]
    unsupported.add_categorical("price", categorical_column(price))
    with assert_raises(contains="require the column missing tag"):
        _ = model.fit(unsupported)
    assert_equal(
        model.get_feature_names_out(),
        ["missingindicator_count", "missingindicator_rate", "missingindicator_active"],
    )
    assert_equal(model.transform(query).shape, nm.Shape(3, 3))
    _ = model.fit(nm.ones[dtype](nm.Shape(3, 4)))
    assert_true(not model.feature_names_in_)


def add_category[dtype: DType, table_dtype: DType](
    mut table: ColumnTable[table_dtype], name: String, missing_row: Int,
) raises:
    var missing = nm.zeros[DType.bool](nm.Shape(3))
    missing.unsafe_set(missing_row, True)
    table.add_categorical(
        name, categorical_column(nm.ones[dtype](nm.Shape(3)), Optional(missing^)),
    )


def heterogeneous_table[dtype: DType](query: Bool) raises -> ColumnTable[dtype]:
    var values = nm.ones[dtype](nm.Shape(3, 2))
    values.unsafe_set(4 if query else 2, nan[dtype]())
    if query:
        values.unsafe_set(1, nan[dtype]())
    var table = ColumnTable(values, ["rate", "price"])
    var colors: List[Optional[String]] = ["blue", None, "red"]
    if query:
        colors = [None, "green", "red"]
    table.add_categorical("color", categorical_column(colors), position=1)
    table.add_strings("label", ["nan", "", "None"], position=0)
    add_category[DType.int64](table, "count", 0 if query else 2)
    add_category[DType.bool](table, "active", 1 if query else 0)
    add_category[DType.float32](table, "fraction", 2 if query else 1)
    add_category[DType.float64](table, "amount", 0 if query else 2)
    return table^


def heterogeneous[dtype: DType]() raises where dtype == DType.float32 or dtype == DType.float64:
    var train = heterogeneous_table[dtype](False)
    var query = heterogeneous_table[dtype](True)
    var model = MissingIndicator[dtype](error_on_new=False)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(query)
    emit(model.fit_transform(train))
    assert_equal(model.features_, [1, 2, 4, 5, 6, 7])
    assert_equal(model.n_features_in_, 8)
    emit(model.fit(train).transform(query))
    emit(model.fit_transform_table(train))
    emit(model.transform_table(query))
    var selected = model.set_output(transform="table").fit_transform_output(train)
    emit(selected[Table])
    emit(model.transform_output(query)[Table])
    var all = MissingIndicator[dtype](features="all")
    emit(all.fit_transform_table(train))
    emit(all.transform_table(query))

    var strict = MissingIndicator[dtype]()
    _ = strict.fit(train)
    with assert_raises(contains="new missing feature"):
        _ = strict.transform(query)
    var renamed = ColumnTable(nm.ones[dtype](nm.Shape(3, 8)), [
        "rate", "label", "color", "price", "count", "active", "fraction", "amount",
    ])
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.transform(renamed)

    var finite_input = ColumnTable(nm.zeros[dtype](nm.Shape(3, 1)), ["n"])
    finite_input.add_strings("label", ["0", "", "nan"], position=0)
    var finite = MissingIndicator[dtype](missing_values=MissingValue[dtype](0), features="all")
    emit(finite.fit_transform_table(finite_input))


def table_cast[dtype: DType]() raises where dtype == DType.float32 or dtype == DType.float64:
    var table = ColumnTable(nm.zeros[dtype](nm.Shape(1, 0)), [])
    var count = nm.ones[DType.int64](nm.Shape(1))
    count.unsafe_set(0, 16777217)
    table.add_numeric("count", count)
    var model = MissingIndicator[dtype](missing_values=MissingValue[dtype](16777216), features="all")
    assert_equal(model.fit_transform(table).unsafe_get(0), dtype == DType.float32)


def main() raises:
    dense[DType.float32]()
    dense[DType.float64]()
    mixed_numeric[DType.float32]()
    mixed_numeric[DType.float64]()
    heterogeneous[DType.float32]()
    heterogeneous[DType.float64]()
    table_cast[DType.float32]()
    table_cast[DType.float64]()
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
