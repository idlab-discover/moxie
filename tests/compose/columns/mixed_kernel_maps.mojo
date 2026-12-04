"""Nystroem and Tensor Sketch feature names through a mixed ColumnTransformer."""
from moxie.utils._categorical import categorical_column
from moxie.base import clone
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer, make_column_selector
from moxie.impute import SimpleImputer
from moxie.kernel_approximation import Nystroem, PolynomialCountSketch
from moxie.pipeline import make_pipeline, make_union
from moxie.preprocessing import OneHotEncoder
from parity_io import FixtureArray, ResultLine
from std.math import inf, nan
from std.testing import assert_equal, assert_raises


def main() raises:
    var missing = nan[DType.float64]()
    var train_values = FixtureArray(
        5, 2, [1.0, 2.0, missing, 7.0, 3.0, 4.0, 4.0, 6.0, 2.0, missing],
    )
    var train = ColumnTable(train_values.as_array[DType.float64](), ["age", "visits"])
    var train_colors: List[Optional[String]] = ["red", "blue", "red", "amber", "blue"]
    train.add_categorical("color", categorical_column(train_colors), position=1)
    var test_values = FixtureArray(3, 2, [8.0, 3.5, missing, missing, 4.0, 1.5])
    var test = ColumnTable(test_values.as_array[DType.float64](), ["visits", "age"])
    var test_colors: List[Optional[String]] = ["green", None, "red"]
    test.add_categorical("color", categorical_column(test_colors), position=0)

    var numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        make_union(
            Nystroem(gamma=0.25, n_components=2, random_state=17),
            PolynomialCountSketch(coef0=1.0, n_components=5, random_state=23),
        ),
    )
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
        "num__nystroem__nystroem0", "num__nystroem__nystroem1",
        "num__polynomialcountsketch__polynomialcountsketch0",
        "num__polynomialcountsketch__polynomialcountsketch1",
        "num__polynomialcountsketch__polynomialcountsketch2",
        "num__polynomialcountsketch__polynomialcountsketch3",
        "num__polynomialcountsketch__polynomialcountsketch4",
        "cat__color_amber", "cat__color_blue", "cat__color_red",
    ]
    var dtypes: List[String] = []
    for _ in range(len(names)):
        dtypes.append("float64")
    var line = ResultLine("mixed_kernel_maps")
    var fitted = model.fit_transform_table(train)
    assert_equal(fitted.schema().names, names)
    assert_equal(fitted.schema().dtypes, dtypes)
    line.add("fit", fitted.values())

    var inference = model.transform_table(test)
    assert_equal(inference.schema().names, names)
    assert_equal(inference.schema().dtypes, dtypes)
    line.add("transform", inference.values())
    var fitted_numeric = model.named_transformers_[Numeric]("num")
    var ordered_test = FixtureArray(3, 2, [3.5, 8.0, missing, missing, 1.5, 4.0])
    var copied_output = fitted_numeric.transform(ordered_test.as_array[DType.float64]())
    ref combined_output = inference.values()
    assert_equal(copied_output.shape[0], 3)
    assert_equal(copied_output.shape[1], 7)
    for row in range(copied_output.shape[0]):
        for column in range(copied_output.shape[1]):
            assert_equal(
                copied_output.unsafe_get(row * copied_output.shape[1] + column),
                combined_output.unsafe_get(row * combined_output.shape[1] + column),
            )

    var nonfinite = FixtureArray(1, 2, [inf[DType.float64](), 2.0])
    var invalid = ColumnTable(nonfinite.as_array[DType.float64](), ["age", "visits"])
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
