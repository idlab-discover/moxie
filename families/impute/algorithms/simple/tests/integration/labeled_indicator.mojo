import numojo as nm
from std.math import nan
from std.testing import assert_equal, assert_raises
from moxie._categorical import CategoricalColumn, StringCategories, categorical_column
from moxie.base import LabeledTransformer
from moxie.compose import ColumnTable
from moxie.impute import MissingIndicator, StringMatrix, StringMissingIndicator
from moxie.impute._plumbing import MissingValue


def emit(table: ColumnTable[DType.float64]) raises:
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
    emit(model.fit_transform_table(train))
    emit(model.transform_table(query))
    emit(model.transform_table(query_values))

    var renamed = ColumnTable(query_values, ["middle", "left", "right"])
    with assert_raises(contains="differ from fitted names"):
        _ = model.transform_table(renamed)
    var strict = MissingIndicator[dtype]()
    _ = strict.fit_transform_table(train)
    with assert_raises(contains="new missing feature"):
        _ = strict.transform_table(query)

    var owned = model.fit_transform_table(X)
    assert_equal(owned._numeric_input().unsafe_get(1), 1.0)
    X.unsafe_set(1, 0)
    assert_equal(owned._numeric_input().unsafe_get(1), 1.0)
    emit(owned)
    emit(model.fit_transform_table(nm.zeros[dtype](nm.Shape(3, 3))))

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

    var cells: List[Optional[String]] = ["a", None, "b", "c", None, "d"]
    var text = StringMatrix(cells, 3, 2)
    var indicator = StringMissingIndicator()
    emit(labeled_fit(indicator, text))
    indicator.fit_named(text, ["color", "letter"])
    emit(indicator.transform_table(text))

    var first: List[Optional[String]] = ["a", "b", None]
    var second: List[Optional[String]] = [None, "c", "d"]
    var columns: List[CategoricalColumn[StringCategories]] = [
        categorical_column(first), categorical_column(second),
    ]
    var categorical = MissingIndicator(features="all")
    emit(categorical.fit_transform_table(columns))
    categorical.fit_named(columns, ["color", "letter"])
    emit(categorical.transform_table(columns))
