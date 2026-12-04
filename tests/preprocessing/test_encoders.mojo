"""Lifecycle contracts for OneHotEncoder and OrdinalEncoder."""
from numojo import NDArray, Shape, Item, zeros
from std.math import isnan
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import ConfigurableTransformOutput, LabeledTransformer, clone
from moxie.compose._table import ColumnTable
from moxie.utils._categorical import categorical_column, CategoricalColumn, StringCategories, NumericCategories
from moxie.preprocessing import InvertiblePreprocessor, OneHotEncoder, OrdinalEncoder
from moxie.preprocessing._vocabulary import StringKind, StringNaNKind, NumericKind


def generic_inverse[P: InvertiblePreprocessor](model: P, Z: P.Transformed) raises -> P.Input:
    # Compile-time trait conformance plus generic dispatch.
    return model.inverse_transform(Z)


def strings(values: List[Optional[String]]) raises -> CategoricalColumn[StringCategories]:
    return categorical_column(values)


def table() raises -> List[CategoricalColumn[StringCategories]]:
    var color: List[Optional[String]] = [Optional[String]("red"), Optional[String]("blue"), None, Optional[String]("red")]
    var size: List[Optional[String]] = [Optional[String]("s"), Optional[String]("m"), Optional[String]("m"), Optional[String]("l")]
    var result: List[CategoricalColumn[StringCategories]] = [strings(color), strings(size)]
    return result^


def test_one_hot() raises:
    var X = table()
    var model = OneHotEncoder(sparse_output=False)
    assert_false(model.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(X)
    var Z = model.fit_transform(X)
    # color: blue, red, None (missing last); size: l, m, s.
    assert_equal(Z.shape[1], 6)
    assert_equal(model.n_features_in_, 2)
    assert_false(Bool(model.categories_[0][2]))
    var names = model.get_feature_names_out()
    assert_equal(names[2], "x0_None")
    assert_equal(names[5], "x1_s")
    var back = generic_inverse(model, Z)
    assert_equal(back[0].get(0).value(), "red")
    assert_false(Bool(back[0].get(2)))
    # Columns with their own dictionaries are translated by value.
    var other: List[Optional[String]] = [Optional[String]("violet"), Optional[String]("red")]
    var sizes: List[Optional[String]] = [Optional[String]("m"), Optional[String]("xl")]
    var unseen: List[CategoricalColumn[StringCategories]] = [strings(other), strings(sizes)]
    with assert_raises(contains="unknown categories ['violet']"):
        _ = model.transform(unseen)
    _ = model.set_params(handle_unknown="ignore")
    _ = model.fit(X)
    var ignored = model.transform(unseen)
    var row_total = Float64(0)
    for j in range(3):
        row_total += ignored.item(0, j)
    assert_equal(row_total, 0)
    # Refit replaces learned state; clone copies configuration only.
    _ = model.set_params(drop="first")
    _ = model.fit(X)
    assert_equal(model.transform(X).shape[1], 4)
    assert_equal(model.drop_idx_.value()[1].value(), 0)
    var copy = clone(model)
    assert_false(copy.__sklearn_is_fitted__())
    assert_equal(copy.drop.value(), "first")
    var named: List[String] = ["color", "size"]
    _ = model.fit_named(X, named)
    assert_equal(model.get_feature_names_out()[0], "color_red")
    _ = model.fit(X)
    assert_false(Bool(model.feature_names_in_))
    # Sparse output stays deferred, including sklearn's default.
    var default = OneHotEncoder()
    with assert_raises(contains="sparse output"):
        _ = default.fit(X)
    with assert_raises(contains="features"):
        var narrow: List[CategoricalColumn[StringCategories]] = [X[0].copy()]
        _ = model.transform(narrow)


def test_infrequent_and_explicit() raises:
    var values: List[Optional[String]] = [Optional[String]("a"), Optional[String]("a"), Optional[String]("a"), Optional[String]("b"), Optional[String]("c")]
    var X: List[CategoricalColumn[StringCategories]] = [strings(values)]
    var model = OneHotEncoder(sparse_output=False, min_frequency=2.0, handle_unknown="infrequent_if_exist")
    var Z = model.fit_transform(X)
    assert_equal(Z.shape[1], 2)
    assert_equal(model.infrequent_categories_.value()[0].value()[1].value(), "c")
    assert_equal(model.get_feature_names_out()[1], "x0_infrequent_sklearn")
    assert_equal(generic_inverse(model, Z)[0].get(4).value(), "infrequent_sklearn")
    # Explicit categories keep caller order; None marks the missing category.
    var cats: List[List[Optional[String]]] = [[Optional[String]("c"), Optional[String]("b"), Optional[String]("a"), None]]
    var ordered = OrdinalEncoder(categories=cats^)
    var codes = ordered.fit_transform(X)
    assert_equal(codes.item(0, 0), 2)
    assert_equal(codes.item(4, 0), 0)
    var bad: List[List[Optional[String]]] = [[None, Optional[String]("a")]]
    var invalid = OrdinalEncoder(categories=bad^)
    with assert_raises(contains="Nan should be the last"):
        _ = invalid.fit(X)


def test_one_hot_transform_warning() raises:
    var train = table()
    var unseen: List[CategoricalColumn[StringCategories]] = [
        strings(["violet", "violet"]), strings(["xl", "m"]),
    ]
    var model = OneHotEncoder[StringKind, DType.float32](
        sparse_output=False, handle_unknown="warn", min_frequency=2.0,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_with_warning(unseen)
    var names: List[String] = ["color", "size"]
    _ = model.fit_named(train, names)
    var result = model.transform_with_warning(unseen)
    assert_equal(result[0].item(0, 1), 1)
    assert_true(result[1].value().startswith("Found unknown categories in columns [0, 1]"))
    assert_false(Bool(model.transform_with_warning(train)[1]))
    var named = ColumnTable(zeros[DType.float64](Shape(2, 0)), [])
    named.add_categorical("color", unseen[0])
    named.add_categorical("size", unseen[1])
    var named_result = model.transform_with_warning(named)
    assert_equal(named_result[1].value(), result[1].value())
    assert_equal(named_result[0].item(0, 1), result[0].item(0, 1))
    var swapped = ColumnTable(zeros[DType.float64](Shape(2, 0)), [])
    swapped.add_categorical("size", unseen[1])
    swapped.add_categorical("color", unseen[0])
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = model.transform_with_warning(swapped)
    _ = model.set_params(handle_unknown="error")
    with assert_raises(contains="unknown categories"):
        _ = model.transform_with_warning(unseen)


def test_ordinal_missing() raises:
    var cells: List[Optional[String]] = [Optional[String]("x"), None, Optional[String]("y")]
    var X: List[CategoricalColumn[StringCategories]] = [strings(cells)]
    # StringKind: missing is sklearn's None, an ordinary final category.
    var plain = OrdinalEncoder()
    assert_equal(plain.fit_transform(X).item(1, 0), 2)
    # StringNaNKind: missing is sklearn's NaN and uses encoded_missing_value.
    var nan_style = OrdinalEncoder[StringNaNKind]()
    assert_true(isnan(nan_style.fit_transform(X).item(1, 0)))
    var coded = OrdinalEncoder[StringNaNKind, DType.int64](encoded_missing_value=-1.0)
    var Z = coded.fit_transform(X)
    assert_equal(Z.item(1, 0), -1)
    assert_false(Bool(generic_inverse(coded, Z)[0].get(1)))
    var integer = OrdinalEncoder[StringNaNKind, DType.int64]()
    with assert_raises(contains="There are missing values"):
        _ = integer.fit(X)
    var unknown = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-5.0)
    _ = unknown.fit(X)
    var other: List[Optional[String]] = [Optional[String]("z")]
    var unseen: List[CategoricalColumn[StringCategories]] = [strings(other)]
    var encoded = unknown.transform(unseen)
    assert_equal(encoded.item(0, 0), -5)
    assert_false(Bool(unknown.inverse_transform(encoded)[0].get(0)))
    assert_equal(clone(unknown).unknown_value.value(), -5)
    assert_equal(unknown.get_feature_names_out()[0], "x0")


def test_numeric() raises:
    var values = zeros[DType.float64](Shape(4))
    values.unsafe_set(0, 2.5)
    values.unsafe_set(1, Float64("nan"))
    values.unsafe_set(2, -1.0)
    values.unsafe_set(3, 2.5)
    var X: List[CategoricalColumn[NumericCategories[DType.float64]]] = [categorical_column(values)]
    var model = OneHotEncoder[NumericKind[DType.float64]](sparse_output=False)
    var Z = model.fit_transform(X)
    var names = model.get_feature_names_out()
    assert_equal(names[0], "x0_-1.0")
    assert_equal(names[2], "x0_nan")
    assert_equal(Z.item(1, 2), 1)
    var counts = zeros[DType.int64](Shape(3))
    counts.unsafe_set(0, 7)
    counts.unsafe_set(1, 3)
    counts.unsafe_set(2, 7)
    var I: List[CategoricalColumn[NumericCategories[DType.int64]]] = [categorical_column(counts)]
    var ordinal = OrdinalEncoder[NumericKind[DType.int64], DType.int64]()
    var codes = ordinal.fit_transform(I)
    assert_equal(codes.item(0, 0), 1)
    assert_equal(codes.item(1, 0), 0)
    assert_equal(ordinal.inverse_transform(codes)[0].get(2).value(), 7)


def fit_labeled[E: LabeledTransformer](
    mut encoder: E, X: E.Input,
) raises -> E.LabeledOutput where conforms_to(E.Target, Deinitable):
    return encoder.fit_transform_table(X)


def test_labeled_output() raises:
    var X = table()
    var named = ColumnTable(zeros[DType.float32](Shape(4, 0)), [])
    named.add_categorical("color", X[0])
    named.add_categorical("size", X[1])
    var swapped = ColumnTable(zeros[DType.float32](Shape(4, 0)), [])
    swapped.add_categorical("size", X[1])
    swapped.add_categorical("color", X[0])

    var onehot = OneHotEncoder[StringKind, DType.float32](sparse_output=False)
    with assert_raises(contains="NotFittedError"):
        _ = onehot.transform_table(named)
    var positional = fit_labeled(onehot, X)
    assert_equal(positional.schema().names[0], "x0_blue")
    var training = onehot.fit_transform_table(named)
    assert_equal(training.schema().names[0], "color_blue")
    assert_equal(training.schema().names[5], "size_s")
    assert_equal(training.schema().dtypes[0], "float32")
    assert_equal(training.values().item(0, 5), 1)
    _ = onehot.fit(named)
    assert_equal(onehot.transform_table(named).values().item(0, 5), 1)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = onehot.transform_table(swapped)
    with assert_raises(contains="NotFittedError"):
        _ = clone(onehot).transform_table(X)
    assert_equal(fit_labeled(onehot, X).schema().names[0], "x0_blue")
    var sparse = OneHotEncoder()
    with assert_raises(contains="sparse output"):
        _ = sparse.fit_transform_table(named)

    var ordinal = OrdinalEncoder[StringKind, DType.int64]()
    var codes = ordinal.fit_transform_table(named)
    assert_equal(codes.schema().names[1], "size")
    assert_equal(codes.schema().dtypes[0], "int64")
    assert_equal(codes._numeric_categories[DType.int64]([0])[0].get(0).value(), 1)
    _ = ordinal.fit(named)
    assert_equal(ordinal.transform_table(named).schema().names[0], "color")
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = ordinal.transform_table(swapped)
    with assert_raises(contains="NotFittedError"):
        _ = clone(ordinal).transform_table(X)
    assert_equal(fit_labeled(ordinal, X).schema().names[1], "x1")

    var single: List[CategoricalColumn[StringCategories]] = [strings(["a", "a"])]
    var drop = OneHotEncoder(sparse_output=False, drop="first")
    var empty = drop.fit_transform_table(single)
    assert_equal(empty.rows(), 2)
    assert_equal(len(empty.schema().names), 0)


def fit_selected[E: ConfigurableTransformOutput](
    mut encoder: E, X: E.Input,
) raises -> E.TransformOutput where conforms_to(E.Target, Deinitable):
    return encoder.set_output(transform="table").fit_transform_output(X)


def test_runtime_output_selection() raises:
    var X = table()
    var named = ColumnTable(zeros[DType.float32](Shape(4, 0)), [])
    named.add_categorical("color", X[0])
    named.add_categorical("size", X[1])
    var swapped = ColumnTable(zeros[DType.float32](Shape(4, 0)), [])
    swapped.add_categorical("size", X[1])
    swapped.add_categorical("color", X[0])

    var onehot = OneHotEncoder[StringKind, DType.float32](sparse_output=False)
    comptime HotArray = type_of(onehot).Transformed
    comptime HotTable = type_of(onehot).LabeledOutput
    with assert_raises(contains="NotFittedError"):
        _ = onehot.transform_output(named)
    with assert_raises(contains="NotFittedError"):
        _ = onehot.transform(named)
    assert_true(onehot.fit_transform_output(X).isa[HotArray]())
    var positional = fit_selected(onehot, X)
    assert_equal(positional[HotTable].schema().names[0], "x0_blue")
    with assert_raises(contains="output must be 'default' or 'table'"):
        _ = onehot.set_output(transform="pandas")
    assert_true(onehot.set_output().transform_output(X).isa[HotTable]())
    assert_equal(onehot.transform(X).item(0, 1), 1)
    var fresh_hot = clone(onehot)
    with assert_raises(contains="NotFittedError"):
        _ = fresh_hot.transform_output(X)
    var named_hot = fresh_hot.fit_transform_output(named)
    assert_equal(named_hot[HotTable].schema().names[0], "color_blue")
    assert_true(fresh_hot.set_output(transform="default").transform_output(named).isa[HotArray]())
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = fresh_hot.transform_output(swapped)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = fresh_hot.transform(swapped)
    assert_true(onehot.transform_output(X).isa[HotTable]())

    var ordinal = OrdinalEncoder[StringKind, DType.int64]()
    with assert_raises(contains="NotFittedError"):
        _ = ordinal.transform(named)
    comptime OrdinalArray = type_of(ordinal).Transformed
    comptime OrdinalTable = type_of(ordinal).LabeledOutput
    var named_codes = ordinal.fit_transform_output(named)
    assert_equal(named_codes[OrdinalArray].item(0, 1), 2)
    _ = ordinal.set_output(transform="table")
    var fresh_ordinal = clone(ordinal)
    var positional_codes = fresh_ordinal.fit_transform_output(X)
    assert_equal(positional_codes[OrdinalTable].schema().names[1], "x1")
    var output = ordinal.transform_output(named)
    assert_equal(output[OrdinalTable].schema().dtypes[1], "int64")
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = ordinal.transform_output(swapped)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = ordinal.transform(swapped)

    var sparse = OneHotEncoder()
    _ = sparse.set_output(transform="table")
    with assert_raises(contains="sparse output"):
        _ = sparse.fit_transform_output(named)

    var duplicate_names = ColumnTable(zeros[DType.float32](Shape(2, 0)), [])
    duplicate_names.add_categorical("a_b", strings(["c", "c"]))
    duplicate_names.add_categorical("a", strings(["b_c", "b_c"]))
    assert_equal(
        fresh_hot.fit_transform_output(duplicate_names)[HotArray].shape[1], 2,
    )
    _ = fresh_hot.set_output(transform="table")
    with assert_raises(contains="column names must be unique"):
        _ = fresh_hot.transform_output(duplicate_names)


def test_raw_named_domain_validation() raises:
    var train = ColumnTable(zeros[DType.float64](Shape(2, 0)), [])
    train.add_strings("color", ["blue", "red"])
    var model = OneHotEncoder(sparse_output=False)
    _ = model.fit(train)
    assert_equal(model.get_feature_names_out(), ["color_blue", "color_red"])

    var wrong_domain = ColumnTable(zeros[DType.float64](Shape(2, 1)), ["color"])
    with assert_raises(contains="requires string storage"):
        _ = model.fit(wrong_domain)
    assert_equal(model.transform(train).item(1, 1), 1)

    var ordinal = OrdinalEncoder[NumericKind[DType.float32]]()
    with assert_raises(contains="requires float32 storage"):
        _ = ordinal.fit(wrong_domain)
    assert_false(ordinal.__sklearn_is_fitted__())


def main() raises:
    test_one_hot()
    test_infrequent_and_explicit()
    test_one_hot_transform_warning()
    test_ordinal_missing()
    test_numeric()
    test_labeled_output()
    test_runtime_output_selection()
    test_raw_named_domain_validation()
    print("PASS encoder lifecycle contracts")
