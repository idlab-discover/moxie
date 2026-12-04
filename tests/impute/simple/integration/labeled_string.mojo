from numojo import Shape, zeros
from moxie.utils._categorical import categorical_column
from std.utils import Variant
from std.testing import assert_equal, assert_raises
from moxie.base import ConfigurableTransformOutput, LabeledTransformer, clone
from moxie.compose import ColumnTable
from moxie.impute import MixedStringSimpleImputer, StringImputationResult, StringMatrix, StringMissingIndicator, StringSimpleImputer


def labeled_fit[T: LabeledTransformer](
    mut model: T, X: T.Input,
) raises -> T.LabeledOutput where conforms_to(T.Target, Deinitable):
    return model.fit_transform_table(X)


def configured_fit[T: ConfigurableTransformOutput](
    mut model: T, X: T.Input, mode: String,
) raises -> T.TransformOutput where conforms_to(T.Target, Deinitable):
    _ = model.set_output(transform=mode)
    return model.fit_transform_output(X)


def emit[dtype: DType](table: ColumnTable[dtype]) raises:
    var schema = table.schema()
    print(table.rows(), len(schema.names))
    for j in range(len(schema.names)):
        print(schema.names[j])
        print(schema.dtypes[j])
        if schema.dtypes[j] == "string":
            for value in table.string_column(j):
                print(value)
        elif schema.dtypes[j] == "category":
            var columns = table.categorical_columns([j])
            for i in range(table.rows()):
                print(columns[0].get(i).value())
        else:
            var values = table._select_numeric([j], False)
            for i in range(values.size):
                print(Int(values.unsafe_get(i)))


def emit(result: StringImputationResult) raises:
    print(result.shape[0], result.shape[1])
    for i in range(result.shape[0]):
        for j in range(result.values.columns()):
            print(result.values.get(i, j).value())
        for k in range(result.indicators.shape[1]):
            print(Int(result.indicators.unsafe_get(i * result.indicators.shape[1] + k)))


def emit_mixed(result: MixedStringSimpleImputer.Transformed) raises:
    print(result.shape[0], result.shape[1])
    for i in range(result.shape[0]):
        for j in range(result.values.columns()):
            var value = result.values.get(i, j).value().copy()
            if value.isa[Int]():
                print("int", value[Int])
            else:
                print("string", value[String])
        for k in range(result.indicators.shape[1]):
            print("bool", Int(result.indicators.unsafe_get(i * result.indicators.shape[1] + k)))


def emit_mixed(labeled: MixedStringSimpleImputer.LabeledOutput) raises:
    for name in labeled.names:
        print(name)
    emit_mixed(labeled.result)


def mixed_output() raises:
    comptime Result = MixedStringSimpleImputer.Transformed
    comptime Labeled = MixedStringSimpleImputer.LabeledOutput
    var X = StringMatrix(["red", None, "blue", None, None, None], 3, 2)
    var query = StringMatrix([None, "0", "", None], 2, 2)
    var model = MixedStringSimpleImputer(
        strategy="most_frequent", keep_empty_features=True, add_indicator=True, copy=False,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_output(query)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_table(query)
    var plain = model.fit_transform_output(X)
    emit_mixed(plain[Result])
    emit_mixed(labeled_fit(model, X))
    var selected = configured_fit(model, X, "table")
    emit_mixed(selected[Labeled])

    _ = model.set_output(transform="table")
    var names: List[String] = ["color", "empty"]
    model.fit_named(X, names)
    names[0] = "changed"
    _ = model.set_output()
    with assert_raises(contains="output must be 'default' or 'table'"):
        _ = model.set_output(transform="pandas")
    var named = model.transform_output(query)
    emit_mixed(named[Labeled])
    var labeled = model.transform_table(query)
    emit_mixed(labeled)

    var cloned = clone(model)
    with assert_raises(contains="NotFittedError"):
        _ = cloned.transform_output(query)
    _ = cloned.set_params(copy=True)
    var refitted = cloned.fit_transform_output(X)
    emit_mixed(refitted[Labeled])
    var reset = model.set_output(transform="default").transform_output(query)
    emit_mixed(reset[Result])

    labeled.result.values.set(0, 0, Variant[String, Int](String("changed")))
    query.set(0, 1, "changed")
    assert_equal(named[Labeled].result.values.get(0, 0).value()[String], "blue")
    assert_equal(named[Labeled].result.values.get(0, 1).value()[String], "0")
    assert_equal(model.transform(query).values.get(0, 0).value()[String], "blue")
    assert_equal(named[Labeled].names[0], "color")
    assert_equal(refitted[Labeled].names[0], "x0")

    model.fit_named(X, ["color", "missingindicator_color"])
    with assert_raises(contains="unique"):
        _ = model.transform_table(query)
    _ = model.set_output(transform="table")
    with assert_raises(contains="unique"):
        _ = model.transform_output(query)
    assert_equal(model.transform(query).shape[1], 4)

    var dropped = MixedStringSimpleImputer(strategy="most_frequent")
    var missing = StringMatrix([None, None], 2, 1)
    var empty = dropped.set_output(transform="table").fit_transform_output(missing)
    emit_mixed(empty[Labeled])


def named_table_input() raises:
    comptime Table = ColumnTable[DType.float64]
    var train = ColumnTable(zeros[DType.float32](Shape(3, 0)), [])
    var colors: List[Optional[String]] = ["blue", None, "amber"]
    train.add_categorical("color", categorical_column(colors))
    train.add_strings("label", ["x", "y", ""])
    var query = Table(zeros[DType.float64](Shape(2, 0)), [])
    var query_colors: List[Optional[String]] = [None, "violet"]
    query.add_categorical("color", categorical_column(query_colors))
    query.add_strings("label", ["", "z"])

    var model = StringSimpleImputer(strategy="most_frequent", add_indicator=True)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(query)
    _ = model.set_output(transform="table")
    var fit_output = model.fit_transform_output(train)
    emit(fit_output[Table])
    emit(model.transform_table(query))
    var replay = model.transform_output(query)
    assert_equal(replay[Table].string_column(0)[0], "amber")
    var dense = model.fit_transform(train)
    assert_equal(dense.values.get(2, 1).value(), "")

    var reordered = Table(zeros[DType.float64](Shape(2, 0)), [])
    reordered.add_strings("label", ["", "z"])
    reordered.add_categorical("color", categorical_column(query_colors))
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.transform(reordered)
    var wrong_type = Table(zeros[DType.float64](Shape(2, 1)), ["color"])
    wrong_type.add_strings("label", ["", "z"])
    with assert_raises(contains="TypeError"):
        _ = model.fit(wrong_type)
    assert_equal(model.transform(query).values.get(0, 0).value(), "amber")
    var cloned = clone(model)
    assert_equal(Bool(cloned.feature_names_in_), False)
    _ = model.fit(StringMatrix(["new", "a"], 1, 2))
    assert_equal(Bool(model.feature_names_in_), False)

    var mixed_train = train.copy()
    var empty_colors: List[Optional[String]] = [None, None, None]
    mixed_train.add_categorical("empty", categorical_column(empty_colors))
    var mixed = MixedStringSimpleImputer(strategy="most_frequent", keep_empty_features=True)
    emit_mixed(mixed.fit_transform_table(mixed_train))

    var indicator = StringMissingIndicator()
    with assert_raises(contains="NotFittedError"):
        _ = indicator.transform(query)
    emit(indicator.fit_transform_table(train))
    _ = indicator.set_output(transform="table")
    var mask_output = indicator.transform_output(query)
    emit(mask_output[Table])
    var fitted_mask = indicator.fit_transform_output(train)
    assert_equal(fitted_mask[Table].schema().names, ["missingindicator_color"])
    assert_equal(indicator.fit(train).transform_table(query).schema().names, ["missingindicator_color"])
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = indicator.transform(reordered)
    assert_equal(indicator.feature_names_in_.value(), ["color", "label"])
    _ = indicator.fit(StringMatrix(["new", "a"], 1, 2))
    assert_equal(Bool(indicator.feature_names_in_), False)

    var sentinel = StringSimpleImputer(strategy="constant", missing_values="NA", fill_value="?")
    var strings = Table(zeros[DType.float64](Shape(2, 0)), [])
    strings.add_strings("marker", ["NA", ""])
    emit(sentinel.fit(strings).transform_table(strings))
    with assert_raises(contains="missing tag"):
        _ = sentinel.fit(train)

    var categorical = StringSimpleImputer(strategy="most_frequent").as_categorical()
    with assert_raises(contains="NotFittedError"):
        _ = categorical.transform(query)
    emit(categorical.fit_transform_table(mixed_train))
    var mixed_query = query.copy()
    var query_empty: List[Optional[String]] = ["new", None]
    mixed_query.add_categorical("empty", categorical_column(query_empty))
    emit(categorical.transform_table(mixed_query))
    assert_equal(categorical.fit(train).transform(query)[0].get(0).value(), "amber")
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = categorical.transform(reordered)
    with assert_raises(contains="TypeError"):
        _ = categorical.fit(wrong_type)
    assert_equal(categorical.get_feature_names_out(), ["color", "label"])
    with assert_raises(contains="NotFittedError"):
        _ = clone(categorical).transform_table(query)
    var lists = query._string_categories([0, 1])
    _ = categorical.fit(lists)
    assert_equal(categorical.get_feature_names_out(), ["x0", "x1"])
    assert_equal(categorical.transform_table(query).schema().names, ["color", "label"])

    var empty = Table(zeros[DType.float64](Shape(3, 0)), [])
    empty.add_categorical("empty", categorical_column(empty_colors))
    emit(categorical.fit_transform_table(empty))
    var categorical_constant = sentinel.as_categorical()
    emit(categorical_constant.fit_transform_table(strings))


def main() raises:
    comptime Table = ColumnTable[DType.float64]
    var X = StringMatrix(["blue", None, "x", None, None, "y", "amber", None, "x"], 3, 3)
    var query = StringMatrix([None, "new", None, "", None, "z"], 2, 3)
    var model = StringSimpleImputer(strategy="most_frequent", add_indicator=True, copy=False)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_table(query)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_output(query)
    var default_result = model.fit_transform_output(X)
    emit(default_result[StringImputationResult])
    var configured = configured_fit(model, X, "table")
    emit(configured[Table])
    var owned = labeled_fit(model, X)
    emit(owned)
    model.fit_named(X, ["color", "empty", "label"])
    emit(model.transform_table(query))
    assert_equal(model.transform(query).values.columns(), 2)
    _ = model.set_output()
    with assert_raises(contains="output must be 'default' or 'table'"):
        _ = model.set_output(transform="pandas")
    var named = model.transform_output(query)
    emit(named[Table])
    var cloned = clone(model)
    with assert_raises(contains="NotFittedError"):
        _ = cloned.transform_output(query)
    _ = cloned.set_params(copy=True)
    var cloned_result = cloned.fit_transform_output(X)
    emit(cloned_result[Table])
    var reset = model.set_output(transform="default").transform_output(query)
    emit(reset[StringImputationResult])
    with assert_raises(contains="NotFittedError"):
        _ = clone(model).transform_table(query)
    assert_equal(X.get(0, 0).value(), "blue")
    X.set(0, 0, "changed")
    assert_equal(owned.string_column(0)[0], "blue")
    assert_equal(configured[Table].string_column(0)[0], "blue")
    assert_equal(default_result[StringImputationResult].values.get(0, 0).value(), "blue")
    assert_equal(owned.schema().names[0], "x0")

    var constant = StringSimpleImputer(
        strategy="constant", fill_value="?", missing_values="NA", keep_empty_features=True,
    )
    emit(constant.fit_transform_table(StringMatrix(["NA", "NA", "猫", "NA"], 2, 2)))

    var empty = StringSimpleImputer(strategy="most_frequent")
    var missing = StringMatrix([None, None], 2, 1)
    var empty_result = empty.set_output(transform="table").fit_transform_output(missing)
    emit(empty_result[Table])
    var indicator_only = StringSimpleImputer(strategy="most_frequent", add_indicator=True)
    var indicator_result = indicator_only.set_output(transform="table").fit_transform_output(missing)
    emit(indicator_result[Table])

    model.fit_named(X, ["color", "empty", "missingindicator_color"])
    with assert_raises(contains="unique"):
        _ = model.transform_table(query)
    _ = model.set_output(transform="table")
    with assert_raises(contains="unique"):
        _ = model.transform_output(query)
    assert_equal(model.transform(query).values.columns(), 2)

    mixed_output()
    named_table_input()
