"""Input-derived kernel feature names through a mixed ColumnTransformer."""
from moxie.utils._categorical import categorical_column
from moxie.base import clone
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer, make_column_selector
from moxie.impute import SimpleImputer
from moxie.kernel_approximation import AdditiveChi2Sampler
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OneHotEncoder
from parity_io import FixtureArray, ResultLine
from std.math import nan
from std.testing import assert_equal, assert_raises


def main() raises:
    var missing = nan[DType.float64]()
    var train_values = FixtureArray(
        5, 2, [0.0, 2.0, missing, 7.0, 3.0, 4.0, 4.0, 6.0, 2.0, missing],
    )
    var train = ColumnTable(train_values.as_array[DType.float64](), ["age", "visits"])
    var train_colors: List[Optional[String]] = ["red", "blue", "red", "amber", "blue"]
    train.add_categorical("color", categorical_column(train_colors), position=1)
    var test_values = FixtureArray(3, 2, [8.0, 3.5, missing, missing, 0.0, 1.5])
    var test = ColumnTable(test_values.as_array[DType.float64](), ["visits", "age"])
    var test_colors: List[Optional[String]] = ["green", None, "red"]
    test.add_categorical("color", categorical_column(test_colors), position=0)

    var numeric = make_pipeline(SimpleImputer(strategy="median"), AdditiveChi2Sampler())
    comptime Numeric = type_of(numeric)
    var numeric_dtypes: List[String] = ["number"]
    var category_dtypes: List[String] = ["category"]
    var model = ColumnTransformer(
        ColumnEntry("num", numeric^, make_column_selector(dtype_include=numeric_dtypes^)),
        ColumnEntry(
            "cat",
            OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
            make_column_selector(dtype_include=category_dtypes^),
        ),
    )
    var names: List[String] = [
        "num__additivechi2sampler_age_sqrt", "num__additivechi2sampler_visits_sqrt",
        "num__additivechi2sampler_age_cos1", "num__additivechi2sampler_visits_cos1",
        "num__additivechi2sampler_age_sin1", "num__additivechi2sampler_visits_sin1",
        "cat__color_amber", "cat__color_blue", "cat__color_red",
    ]
    var line = ResultLine("mixed_additive_chi2")
    var fitted = model.fit_transform_table(train)
    assert_equal(fitted.schema().names, names)
    var dtypes: List[String] = []
    for _ in range(len(names)):
        dtypes.append("float64")
    assert_equal(fitted.schema().dtypes, dtypes)
    line.add("fit", fitted.values())

    var inference = model.transform_table(test)
    assert_equal(inference.schema().names, names)
    assert_equal(inference.schema().dtypes, dtypes)
    line.add("transform", inference.values())

    var negative = FixtureArray(1, 2, [-1.0, 2.0])
    var invalid = ColumnTable(negative.as_array[DType.float64](), ["age", "visits"])
    var invalid_colors: List[Optional[String]] = ["blue"]
    invalid.add_categorical("color", categorical_column(invalid_colors))
    with assert_raises(contains="input must be nonnegative"):
        _ = model.fit_transform_table(invalid)
    line.add("after_failed_refit", model.transform_table(test).values())

    var copied_numeric = model.named_transformers_[Numeric]("num")
    assert_equal(copied_numeric.estimator.get_n_features_in(), 2)
    _ = copied_numeric.estimator.set_params(sample_steps=1)
    assert_equal(len(copied_numeric.get_feature_names_out()), 2)
    assert_equal(model.get_feature_names_out(), names)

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
