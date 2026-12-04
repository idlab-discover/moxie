"""Exercise typed entry-list reuse and growth in a scoped compiler probe."""

from moxie.utils._categorical import categorical_column
from moxie.compose import (
    ColumnComponent,
    ColumnEntry,
    ColumnList,
    ColumnTable,
    ColumnTransformer,
)
from moxie.impute import SimpleImputer
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OneHotEncoder, StandardScaler
from numojo import Shape, zeros
from std.math import abs, nan, sqrt
from std.sys import get_defined_int
from std.testing import assert_equal, assert_true


def check[L: ColumnList, R: ColumnComponent](
    mut model: ColumnTransformer[L, R],
    train: ColumnTable[L.dtype],
    test: ColumnTable[L.dtype],
) raises:
    var fitted = model.fit_transform_table(train)
    var predicted = model.transform_table(test)
    var names: List[String] = ["num__count", "num__age", "cat__color_blue", "cat__color_red"]
    ref spans = model.output_indices_.value()
    var entries: List[String] = ["num", "cat"]
    comptime if L.size == 4:
        names.extend([
            "num_again__count",
            "num_again__age",
            "cat_again__color_blue",
            "cat_again__color_red",
        ])
        entries.extend(["num_again", "cat_again"])
    for index in range(len(entries)):
        assert_equal(spans[entries[index]].start, 2 * index)
        assert_equal(spans[entries[index]].stop, 2 * (index + 1))
    assert_equal(fitted.schema().names, names)
    assert_equal(predicted.schema().names, names)
    assert_equal(fitted.rows(), 3)
    assert_equal(predicted.rows(), 1)
    ref fitted_values = fitted.values()
    ref predicted_values = predicted.values()
    var scale = sqrt(Float64(1.5))
    for start in range(0, len(names), 4):
        for row in range(3):
            var offset = row * len(names) + start
            var scaled = Float64(row - 1) * scale
            assert_true(abs(fitted_values.unsafe_get(offset).cast[DType.float64]() - scaled) < 1e-12)
            assert_true(abs(fitted_values.unsafe_get(offset + 1).cast[DType.float64]() - scaled) < 1e-12)
            assert_equal(fitted_values.unsafe_get(offset + 2).cast[DType.float64](), 1.0 if row == 1 else 0.0)
            assert_equal(fitted_values.unsafe_get(offset + 3).cast[DType.float64](), 0.0 if row == 1 else 1.0)
        for offset in range(4):
            assert_equal(predicted_values.unsafe_get(start + offset), 0.0)


def main() raises:
    var ages = zeros[DType.float64](Shape(3, 1))
    ages.unsafe_set(1, nan[DType.float64]())
    ages.unsafe_set(2, 2.0)
    var counts = zeros[DType.int64](Shape(3))
    counts.unsafe_set(0, 1)
    counts.unsafe_set(1, 2)
    counts.unsafe_set(2, 3)
    var train = ColumnTable(ages, ["age"])
    train.add_numeric("count", counts)
    train.add_categorical("color", categorical_column(["red", "blue", "red"]))

    var test = ColumnTable(zeros[DType.float64](Shape(1, 0)), [])
    test.add_categorical("color", categorical_column(["green"]))
    var count = zeros[DType.int64](Shape(1))
    count.unsafe_set(0, 2)
    test.add_numeric("count", count)
    var age = zeros[DType.float64](Shape(1))
    age.unsafe_set(0, nan[DType.float64]())
    test.add_numeric("age", age)

    var numeric_columns: List[String] = ["count", "age"]
    var categorical_columns: List[String] = ["color"]
    var num = ColumnEntry(
        "num",
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
        numeric_columns^,
    )
    var cat = ColumnEntry(
        "cat",
        OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
        categorical_columns^,
    )
    var model = ColumnTransformer(num.copy(), cat.copy())
    check(model, train, test)
    comptime variant = get_defined_int["MOXIE_COLUMN_COST_CASE", 0]()
    comptime if variant == 1:
        var reused = ColumnTransformer(num^, cat^)
        check(reused, train, test)
    elif variant == 2:
        var num_again = num.copy()
        num_again.name = "num_again"
        var cat_again = cat.copy()
        cat_again.name = "cat_again"
        var wider = ColumnTransformer(num^, cat^, num_again^, cat_again^)
        check(wider, train, test)
