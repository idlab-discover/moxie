"""LatentDirichletAllocation feature names through a mixed ColumnTransformer."""
from moxie.utils._categorical import categorical_column
from moxie.base import clone
from moxie.compose import (
    ColumnEntry,
    ColumnTable,
    ColumnTransformer,
    make_column_selector,
)
from moxie.decomposition import LatentDirichletAllocation
from moxie.impute import SimpleImputer
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OneHotEncoder
from numojo import Shape, zeros
from parity_io import FixtureArray, ResultLine
from std.math import nan
from std.testing import assert_equal, assert_raises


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
        [0.0, missing, 2.0, 7.0, 8.0, 12.0],
        [12, 10, 7, 3, 2, 1],
        ["red", "blue", "red", "amber", "blue", "amber"],
        0,
    )
    var test = table([missing, 0.0, 3.0], [0, 0, 9], ["green", None, "red"], 2)
    assert_equal(train.schema().dtypes, ["int64", "float64", "category"])
    assert_equal(test.schema().names, ["reading", "color", "count"])

    var numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        LatentDirichletAllocation(
            n_components=2,
            learning_method="online",
            batch_size=3,
            max_iter=8,
            random_state=0,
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
        "num__latentdirichletallocation0",
        "num__latentdirichletallocation1",
        "cat__color_amber",
        "cat__color_blue",
        "cat__color_red",
    ]
    var dtypes: List[String] = ["float64", "float64", "float64", "float64", "float64"]
    var line = ResultLine("mixed_lda")
    var fitted = model.fit_transform_table(train)
    assert_equal(fitted.schema().names, names)
    assert_equal(fitted.schema().dtypes, dtypes)
    line.add("fit", fitted.values())

    var inference = model.transform_table(test)
    assert_equal(inference.schema().names, names)
    assert_equal(inference.schema().dtypes, dtypes)
    line.add("transform", inference.values())

    var fitted_numeric = model.named_transformers_[Numeric]("num")
    var ordered_test = FixtureArray(3, 2, [0.0, missing, 0.0, 0.0, 9.0, 3.0])
    var copied_output = fitted_numeric.transform(ordered_test.as_array[DType.float64]())
    assert_equal(copied_output.shape, Shape(3, 2))
    ref combined_output = inference.values()
    for row in range(copied_output.shape[0]):
        for column in range(copied_output.shape[1]):
            assert_equal(
                copied_output.unsafe_get(row * copied_output.shape[1] + column),
                combined_output.unsafe_get(row * len(names) + column),
            )

    var invalid = table([-1.0], [0], ["blue"], 0)
    with assert_raises(contains="Negative values"):
        _ = model.fit_transform_table(invalid)
    var after_failed_refit = model.transform_table(test)
    ref unchanged_output = after_failed_refit.values()
    assert_equal(unchanged_output.shape, combined_output.shape)
    for index in range(combined_output.shape[0] * combined_output.shape[1]):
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
