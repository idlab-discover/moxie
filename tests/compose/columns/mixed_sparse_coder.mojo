"""SparseCoder feature names through a mixed ColumnTransformer."""

from std.math import nan
from std.testing import assert_equal, assert_raises

from moxie.utils._categorical import categorical_column
from moxie.base import clone
from moxie.compose import (
    ColumnEntry,
    ColumnTable,
    ColumnTransformer,
    make_column_selector,
)
from moxie.decomposition import SparseCoder
from moxie.impute import SimpleImputer
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OneHotEncoder
from numojo import Shape, zeros
from parity_io import FixtureArray, ResultLine


def table(
    readings: List[Float64],
    counts: List[Int64],
    colors: List[Optional[String]],
    count_position: Int,
) raises -> ColumnTable[]:
    var readings_array = FixtureArray(len(readings), 1, readings.copy())
    var counts_array = zeros[DType.int64](Shape(len(counts)))
    for row in range(len(counts)):
        counts_array.unsafe_set(row, counts[row])
    var result = ColumnTable(readings_array.as_array[DType.float64](), ["reading"])
    result.add_categorical("color", categorical_column(colors))
    result.add_numeric("count", counts_array, position=count_position)
    return result^


def main() raises:
    var missing = nan[DType.float64]()
    var train = table(
        [0.0, missing, -2.0, 1.0, 4.0],
        [2, -1, 3, 0, 1],
        ["red", "blue", "red", "amber", "blue"],
        0,
    )
    var test = table([missing, 0.5, -3.0], [-2, 0, 2], ["green", None, "red"], 2)
    assert_equal(train.schema().dtypes, ["int64", "float64", "category"])
    assert_equal(test.schema().names, ["reading", "color", "count"])

    var dictionary = FixtureArray(3, 2, [1.0, 0.0, 0.0, 1.0, 0.5, -0.5])
    var numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        SparseCoder(
            dictionary.as_array[DType.float64](),
            transform_algorithm="threshold",
            transform_alpha=0.5,
        ),
    )
    comptime Numeric = type_of(numeric)
    var number: List[String] = ["number"]
    var category: List[String] = ["category"]
    var model = ColumnTransformer(
        ColumnEntry("num", numeric^, make_column_selector(dtype_include=number^)),
        ColumnEntry(
            "cat",
            OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
            make_column_selector(dtype_include=category^),
        ),
    )

    var names: List[String] = [
        "num__sparsecoder0",
        "num__sparsecoder1",
        "num__sparsecoder2",
        "cat__color_amber",
        "cat__color_blue",
        "cat__color_red",
    ]
    var dtypes = List[String](length=len(names), fill="float64")
    var line = ResultLine("mixed_sparse_coder")
    var fitted = model.fit_transform_table(train)
    assert_equal(fitted.schema().names, names)
    assert_equal(fitted.schema().dtypes, dtypes)
    line.add("fit", fitted.values())

    var inference = model.transform_table(test)
    assert_equal(inference.schema().names, names)
    assert_equal(inference.schema().dtypes, dtypes)
    line.add("transform", inference.values())

    var fitted_numeric = model.named_transformers_[Numeric]("num")
    var numeric_inputs: List[String] = ["count", "reading"]
    assert_equal(
        fitted_numeric.get_feature_names_out(numeric_inputs^),
        ["sparsecoder0", "sparsecoder1", "sparsecoder2"],
    )

    var invalid = table([missing], [0], ["blue"], 0)
    with assert_raises(contains="ValueError: Dictionary and X have different numbers of features:"):
        _ = model.fit_transform_table(invalid)
    var after_failed_refit = model.transform_table(test)
    ref unchanged_output = after_failed_refit.values()
    ref combined_output = inference.values()
    assert_equal(unchanged_output.shape, combined_output.shape)
    for index in range(combined_output.size):
        assert_equal(unchanged_output.unsafe_get(index), combined_output.unsafe_get(index))
    line.add("after_failed_refit", unchanged_output)

    var fresh = clone(model)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.transform_table(test)
    _ = fresh.fit_transform_table(train)
    line.add("cloned_transform", fresh.transform_table(test).values())

    line.emit()
    for name in model.get_feature_names_out():
        print(String("name|", name))
    ref spans = model.output_indices_.value()
    for name in ["num", "cat", "remainder"]:
        ref span = spans[name]
        print(String("span|", name, "|", span.start, "|", span.stop))
