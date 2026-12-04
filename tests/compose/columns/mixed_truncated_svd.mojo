"""TruncatedSVD feature names through a mixed ColumnTransformer."""
from std.math import inf, nan
from std.testing import assert_equal, assert_raises
from moxie.utils._categorical import categorical_column
from moxie.base import clone
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer, make_column_selector
from moxie.decomposition import TruncatedSVD
from moxie.impute import SimpleImputer
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OneHotEncoder
from parity_io import FixtureArray, ResultLine


def main() raises:
    var missing = nan[DType.float64]()
    var train_values = FixtureArray(
        5, 2, [2.0, 1.0, missing, 4.0, 8.0, 3.0, 5.0, 7.0, 1.0, missing],
    )
    var train = ColumnTable(train_values.as_array[DType.float64](), ["left", "right"])
    var train_colors: List[Optional[String]] = ["red", "blue", "red", "amber", "blue"]
    train.add_categorical("color", categorical_column(train_colors), position=1)
    var test_values = FixtureArray(3, 2, [1.0, 5.0, missing, missing, 3.0, 2.0])
    var test = ColumnTable(test_values.as_array[DType.float64](), ["right", "left"])
    var test_colors: List[Optional[String]] = ["green", None, "red"]
    test.add_categorical("color", categorical_column(test_colors), position=0)

    var numeric = make_pipeline(
        SimpleImputer(strategy="median"), TruncatedSVD(1, random_state=17),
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
        "num__truncatedsvd0", "cat__color_amber", "cat__color_blue", "cat__color_red",
    ]
    var dtypes: List[String] = ["float64", "float64", "float64", "float64"]
    var line = ResultLine("mixed_truncated_svd")
    var fitted = model.fit_transform_table(train)
    assert_equal(fitted.schema().names, names)
    assert_equal(fitted.schema().dtypes, dtypes)
    line.add("fit", fitted.values())

    var inference = model.transform_table(test)
    assert_equal(inference.schema().names, names)
    assert_equal(inference.schema().dtypes, dtypes)
    line.add("transform", inference.values())

    var fitted_numeric = model.named_transformers_[Numeric]("num")
    var ordered_test = FixtureArray(3, 2, [5.0, 1.0, missing, missing, 2.0, 3.0])
    var copied_output = fitted_numeric.transform(ordered_test.as_array[DType.float64]())
    assert_equal(copied_output.shape[0], 3)
    assert_equal(copied_output.shape[1], 1)
    ref combined_output = inference.values()
    for row in range(copied_output.shape[0]):
        assert_equal(copied_output.unsafe_get(row), combined_output.unsafe_get(row * len(names)))

    var nonfinite = FixtureArray(1, 2, [inf[DType.float64](), 0.0])
    var invalid = ColumnTable(nonfinite.as_array[DType.float64](), ["left", "right"])
    var invalid_colors: List[Optional[String]] = ["blue"]
    invalid.add_categorical("color", categorical_column(invalid_colors))
    with assert_raises(contains="ValueError"):
        _ = model.fit_transform_table(invalid)
    line.add("after_failed_refit", model.transform_table(test).values())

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
