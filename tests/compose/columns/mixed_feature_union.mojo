"""FeatureUnion inside the numeric branch of a mixed ColumnTransformer."""
from moxie.utils._categorical import categorical_column
from moxie.base import clone
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer, make_column_selector
from moxie.decomposition import PCA
from moxie.impute import SimpleImputer
from moxie.pipeline import make_pipeline, make_union
from moxie.preprocessing import OneHotEncoder, StandardScaler
from numojo import NDArray, Shape, zeros
from parity_io import ResultLine
from std.math import nan
from std.testing import assert_equal, assert_raises


def measurements(left: List[Float64], right: List[Float64]) raises -> NDArray[DType.float64]:
    var values = zeros[DType.float64](Shape(len(left), 2))
    for row in range(len(left)):
        values.unsafe_set(row * 2, left[row])
        values.unsafe_set(row * 2 + 1, right[row])
    return values^


def main() raises:
    var missing = nan[DType.float64]()
    var train = ColumnTable(
        measurements([10.0, missing, 30.0, 40.0, 20.0], [2.0, 7.0, 4.0, 6.0, missing]),
        ["age", "visits"],
    )
    var train_colors: List[Optional[String]] = ["red", "blue", "red", "amber", "blue"]
    train.add_categorical("color", categorical_column(train_colors), position=1)
    var test = ColumnTable(
        measurements([8.0, missing, 4.0], [35.0, missing, 15.0]), ["visits", "age"],
    )
    var test_colors: List[Optional[String]] = ["green", None, "red"]
    test.add_categorical("color", categorical_column(test_colors), position=0)

    var numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        make_union(StandardScaler(), PCA(1, svd_solver="full")),
    )
    comptime Numeric = type_of(numeric)
    var numeric_dtypes: List[String] = ["number"]
    var categorical_names: List[String] = ["color"]
    var model = ColumnTransformer(
        ColumnEntry("num", numeric^, make_column_selector(dtype_include=numeric_dtypes^)),
        ColumnEntry("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), categorical_names^),
    )
    var line = ResultLine("mixed_feature_union")
    var fitted_output = model.fit_transform_table(train)
    var names = model.get_feature_names_out()
    var expected_names: List[String] = [
        "num__standardscaler__age", "num__standardscaler__visits", "num__pca__pca0",
        "cat__color_amber", "cat__color_blue", "cat__color_red",
    ]
    assert_equal(names, expected_names)
    assert_equal(fitted_output.schema().names, names)
    var expected_dtypes: List[String] = [
        "float64", "float64", "float64", "float64", "float64", "float64",
    ]
    assert_equal(fitted_output.schema().dtypes, expected_dtypes)
    line.add("fit", fitted_output.values())
    var inference = model.transform_table(test)
    assert_equal(inference.schema().names, names)
    assert_equal(inference.schema().dtypes, fitted_output.schema().dtypes)
    line.add("transform", inference.values())

    var missing_color = ColumnTable(measurements([2.0], [4.0]), ["age", "visits"])
    with assert_raises(contains="not a column"):
        _ = model.fit_transform_table(missing_color)
    line.add("after_failed_refit", model.transform_table(test).values())
    var fitted_numeric = model.named_transformers_[Numeric]("num")
    fitted_numeric.estimator.verbose_feature_names_out = False
    var numeric_names: List[String] = ["age", "visits"]
    assert_equal(fitted_numeric.get_feature_names_out(numeric_names^)[0], "age")
    assert_equal(model.get_feature_names_out(), names)
    var fresh = clone(model)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.get_feature_names_out()
    var cloned_output = fresh.fit_transform_table(train)
    assert_equal(cloned_output.schema().names, names)
    ref fitted_values = fitted_output.values()
    ref cloned_values = cloned_output.values()
    assert_equal(cloned_values.shape, fitted_values.shape)
    for index in range(fitted_values.size):
        assert_equal(cloned_values.unsafe_get(index), fitted_values.unsafe_get(index))
    line.emit()
    for name in names:
        print(String("name|", name))
    ref spans = model.output_indices_.value()
    for name in ["num", "cat", "remainder"]:
        ref span = spans[name]
        print(String("span|", name, "|", span.start, "|", span.stop))
