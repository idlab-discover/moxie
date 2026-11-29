from std.testing import assert_equal, assert_raises
from moxie.base import LabeledTransformer, clone
from moxie.compose import ColumnTable
from moxie.impute import MixedStringSimpleImputer, StringMatrix, StringSimpleImputer


def labeled_fit[T: LabeledTransformer](
    mut model: T, X: T.Input,
) raises -> T.LabeledOutput where conforms_to(T.Target, Deinitable):
    return model.fit_transform_table(X)


def emit(table: ColumnTable[DType.float64]) raises:
    var schema = table.schema()
    print(table.rows(), len(schema.names))
    for j in range(len(schema.names)):
        print(schema.names[j])
        print(schema.dtypes[j])
        if schema.dtypes[j] == "string":
            for value in table.string_column(j):
                print(value)
        else:
            var values = table._select_numeric([j], False)
            for i in range(values.size):
                print(Int(values.unsafe_get(i)))


def main() raises:
    comptime assert not conforms_to(MixedStringSimpleImputer, LabeledTransformer)
    var X = StringMatrix(["blue", None, "x", None, None, "y", "amber", None, "x"], 3, 3)
    var query = StringMatrix([None, "new", None, "", None, "z"], 2, 3)
    var model = StringSimpleImputer(strategy="most_frequent", add_indicator=True, copy=False)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_table(query)
    var owned = labeled_fit(model, X)
    emit(owned)
    model.fit_named(X, ["color", "empty", "label"])
    emit(model.transform_table(query))
    with assert_raises(contains="NotFittedError"):
        _ = clone(model).transform_table(query)
    assert_equal(model.transform(query).values.columns(), 2)
    assert_equal(X.get(0, 0).value(), "blue")
    X.set(0, 0, "changed")
    assert_equal(owned.string_column(0)[0], "blue")
    assert_equal(owned.schema().names[0], "x0")

    var constant = StringSimpleImputer(
        strategy="constant", fill_value="?", missing_values="NA", keep_empty_features=True,
    )
    emit(constant.fit_transform_table(StringMatrix(["NA", "NA", "猫", "NA"], 2, 2)))

    var empty = StringSimpleImputer(strategy="most_frequent")
    var missing = StringMatrix([None, None], 2, 1)
    emit(empty.fit_transform_table(missing))
    var indicator_only = StringSimpleImputer(strategy="most_frequent", add_indicator=True)
    emit(indicator_only.fit_transform_table(missing))

    model.fit_named(X, ["color", "empty", "missingindicator_color"])
    with assert_raises(contains="unique"):
        _ = model.transform_table(query)
