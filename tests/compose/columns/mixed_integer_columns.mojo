"""Int64 features in a mixed numeric pipeline with a categorical branch."""
from moxie._categorical import categorical_column
from moxie._feature_metadata import FeatureNamesOut
from moxie.base import ConfigurableTransformOutput, UnsupervisedEstimator, clone
from moxie.compose import (
    ColumnEntry, ColumnTable, ColumnTransformer, EndColumns,
    make_column_selector,
)
from moxie.impute import SimpleImputer
from moxie.isotonic import IsotonicRegression
from moxie.metadata_routing import MetadataRequest, TransformCopyRequestProvider
from moxie.pipeline import Passthrough, make_pipeline
from moxie.preprocessing import OneHotEncoder, StandardScaler
from numojo import NDArray, NDArrayStrides, Shape, zeros
from parity_io import ResultLine
from std.math import nan
from std.testing import assert_almost_equal, assert_equal, assert_false, assert_raises, assert_true


def selected_output[T: ConfigurableTransformOutput](
    model: T, X: T.Input,
) raises -> T.TransformOutput:
    return model.transform_output(X)


@fieldwise_init
struct CopyProbe[dtype: DType = DType.float32](
    Copyable, FeatureNamesOut, TransformCopyRequestProvider, UnsupervisedEstimator,
):
    """Make forwarded Boolean values observable in the positional remainder."""
    comptime Input = NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime Transformed = Self.Input
    comptime Params = MetadataRequest["copy"]

    var request: Self.Params

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.request.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.request = params.copy()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self.request.copy())

    def __sklearn_is_fitted__(self) -> Bool:
        return True

    def get_transform_request(self) -> Self.Params:
        return self.request.copy()

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None,
    ) raises -> List[String]:
        return input_features.copy().or_else(List[String]())

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        return self

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        return X.copy()

    def transform(self, X: Self.Input, copy: Optional[Bool]) raises -> Self.Transformed:
        var output = X.copy()
        output.unsafe_set(1, Scalar[Self.dtype](10.0) if copy.value() else Scalar[Self.dtype](-10.0))
        return output^


def check_positional_output() raises:
    comptime Dense = NDArray[DType.float32]
    comptime Table = ColumnTable[DType.float32]
    var X = zeros[DType.float32](Shape(2, 1))
    X.unsafe_set(1, 2.5)
    var request = MetadataRequest["copy"]()
    request.set(True)
    var model = ColumnTransformer(EndColumns[DType.float32](), remainder=CopyProbe(request^))
    var fitted = model.set_output(transform="table").fit_transform_output(X)
    assert_true(fitted.isa[Table]())
    assert_equal(fitted[Table].schema().names, ["remainder__x0"])
    assert_equal(fitted[Table].schema().dtypes, ["float32"])
    var selected = selected_output(model, X)
    assert_true(selected.isa[Table]())
    assert_equal(selected[Table].values().unsafe_get(1), Float32(2.5))
    var reset = model.set_output(transform="default").fit_transform_output(X)
    assert_true(reset.isa[Dense]())
    assert_equal(reset[Dense].unsafe_get(1), Float32(2.5))
    assert_true(selected_output(model, X).isa[Dense]())
    assert_equal(model.transform(X, metadata={"copy": True}).unsafe_get(1), Float32(10.0))
    assert_equal(model.transform(X, metadata={"copy": False}).unsafe_get(1), Float32(-10.0))
    assert_equal(model.transform(X, metadata={}).unsafe_get(1), Float32(2.5))
    var explicit_table = model.transform_table(X, metadata={"copy": True})
    assert_equal(explicit_table.schema().names, ["remainder__x0"])
    assert_equal(explicit_table.schema().dtypes, ["float32"])
    assert_equal(explicit_table.rows(), X.shape[0])
    assert_equal(explicit_table.values().unsafe_get(1), Float32(10.0))
    assert_equal(model.transform_output(X, metadata={"copy": False})[Dense].unsafe_get(1), Float32(-10.0))
    var routed_table = model.set_output(transform="table").transform_output(X, metadata={"copy": False})
    assert_equal(routed_table[Table].values().unsafe_get(1), Float32(-10.0))
    assert_equal(model.transform_output(X, metadata={})[Table].values().unsafe_get(1), Float32(2.5))
    assert_equal(X.unsafe_get(1), Float32(2.5))
    var disabled = MetadataRequest["copy"]()
    _ = model.set_params(remainder_params=disabled.copy())
    assert_equal(model.transform(X, metadata={"copy": False}).unsafe_get(1), Float32(-10.0))
    _ = model.fit(X)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.transform_output(X, metadata={"copy": False})
    disabled.set(False)
    _ = model.set_params(remainder_params=disabled^).fit(X)
    with assert_raises(contains="TypeError"):
        _ = model.transform(X, metadata={"copy": False})


def check_positional_fit_weights() raises:
    comptime Dense = NDArray[DType.float32]
    comptime Table = ColumnTable[DType.float32]
    var X = zeros[DType.float32](Shape(2, 1))
    X.unsafe_set(1, 4.0)
    var weight = zeros[DType.float32](Shape(2))
    weight.unsafe_set(0, 1.0)
    weight.unsafe_set(1, 3.0)
    var metadata = {"sample_weight": weight^}
    var scaler = StandardScaler[DType.float32](with_std=False)
    var model = ColumnTransformer(EndColumns[DType.float32](), remainder=scaler.copy())
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.fit(X, metadata=metadata)
    assert_false(model.__sklearn_is_fitted__())
    _ = scaler.set_fit_request(sample_weight=True)
    _ = model.set_params(remainder=scaler^)
    var result = model.fit_transform(X, metadata=metadata)
    assert_almost_equal(result.item(0, 0), Float32(-3.0))
    assert_almost_equal(result.item(1, 0), Float32(1.0))
    var labeled = model.fit_transform_table(X, metadata=metadata)
    assert_equal(labeled.schema().names, ["remainder__x0"])
    assert_equal(labeled.schema().dtypes, ["float32"])
    assert_equal(labeled.rows(), X.shape[0])
    assert_almost_equal(labeled.values().item(0, 0), Float32(-3.0))
    var dense_output = model.fit_transform_output(X, metadata=metadata)
    assert_almost_equal(dense_output[Dense].item(0, 0), Float32(-3.0))
    var table_output = model.set_output(transform="table").fit_transform_output(X, metadata=metadata)
    assert_equal(table_output[Table].schema().names, labeled.schema().names)
    assert_almost_equal(table_output[Table].values().item(0, 0), Float32(-3.0))
    _ = model.fit(X, metadata={})
    assert_almost_equal(model.transform(X).item(0, 0), Float32(-2.0))
    # A configured estimator may request weights even when it has no columns.
    var empty = zeros[DType.float32](Shape(2, 0))
    assert_equal(model.fit_transform(empty, metadata=metadata).shape[1], 0)


def check_pipeline_branch_copy() raises:
    var X = zeros[DType.float32](Shape(2, 2))
    var left_request = MetadataRequest["copy"]()
    left_request.set("left_copy")
    var right_request = MetadataRequest["copy"]()
    right_request.set("right_copy")
    var columns = ColumnTransformer(
        ColumnEntry[CopyProbe[], DType.float32]("left", CopyProbe(left_request^), [0]),
        remainder=CopyProbe(right_request^),
        n_jobs=2,
    )
    var table = ColumnTable(X.copy(), ["left", "right"])
    var positional = make_pipeline(
        columns.copy(), StandardScaler[DType.float32](with_mean=False, with_std=False),
    )
    _ = positional.fit(X)
    var named = make_pipeline(
        (columns^).as_table_transformer(), StandardScaler[DType.float32](with_mean=False, with_std=False),
    )
    _ = named.fit(table)
    for left in [True, False]:
        var metadata = {"left_copy": left, "right_copy": not left}
        var positional_output = positional.transform(X, metadata=metadata)
        var named_output = named.transform(table, metadata=metadata)
        var expected = Float32(10.0) if left else Float32(-10.0)
        assert_equal(positional_output.item(1, 0), expected)
        assert_equal(positional_output.item(1, 1), -expected)
        assert_equal(named_output.item(1, 0), expected)
        assert_equal(named_output.item(1, 1), -expected)

    var one_column = zeros[DType.float32](Shape(2, 1))
    var one_column_table = ColumnTable(one_column.copy(), ["left"])
    _ = positional.fit(one_column)
    _ = named.fit(one_column_table)
    var metadata = {"left_copy": True, "right_copy": False}
    var positional_output = positional.transform(one_column, metadata=metadata)
    var named_output = named.transform(one_column_table, metadata=metadata)
    assert_equal(positional_output.shape[1], 1)
    assert_equal(named_output.shape[1], 1)
    assert_equal(positional_output.item(1, 0), Float32(10.0))
    assert_equal(named_output.item(1, 0), Float32(10.0))


def check_training_copy[dtype: DType]() raises:
    comptime Dense = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var backing = zeros[dtype](Shape(2, 4))
    var X = backing.view_with_layout(Shape(2, 2), NDArrayStrides(4, 2), 0)
    var named = Table(X.copy(), ["left", "right"])
    var left_request = MetadataRequest["copy"]()
    left_request.set("left_copy")
    var right_request = MetadataRequest["copy"]()
    right_request.set("right_copy")
    var scale = StandardScaler[dtype](with_mean=False, with_std=False)
    _ = scale.set_transform_request(copy="unused_copy")
    _ = scale.set_fit_request(sample_weight="train_weight")
    var branch = make_pipeline(CopyProbe[dtype](left_request^), scale.copy())
    var model = ColumnTransformer(
        ColumnEntry[type_of(branch), dtype]("left", branch^, [0]), remainder=CopyProbe[dtype](right_request^),
    )
    with assert_raises(contains="unexpected metadata keys"):
        _ = model.fit(X, copy_metadata={"extra": True})
    assert_false(model.__sklearn_is_fitted__())
    var final_request = MetadataRequest["copy"]()
    final_request.set("final_copy")
    var final = CopyProbe[dtype](final_request^)
    var positional_pipeline = make_pipeline(clone(model), final.copy())
    var table_pipeline = make_pipeline(clone(model).as_table_transformer(), final^)
    var result = ResultLine("column_training_copy_32" if dtype == DType.float32 else "column_training_copy_64")
    var weights = zeros[dtype](Shape(2))
    weights.unsafe_set(0, Scalar[dtype](1.0))
    weights.unsafe_set(1, Scalar[dtype](3.0))
    var weight_metadata = {"train_weight": weights^}
    var joint_flags = {"left_copy": True, "right_copy": False}
    result.add("joint_positional", model.fit_transform_table(
        X, copy_metadata=joint_flags, metadata=weight_metadata,
    ).values())
    var nested = ColumnTransformer(EndColumns[dtype](), remainder=clone(model))
    result.add("joint_nested", nested.fit_transform(
        X, copy_metadata=joint_flags, metadata=weight_metadata,
    ))
    var input_before = backing.copy()
    for left in [True, False]:
        var flags = {"left_copy": left, "right_copy": not left}
        var suffix = "_true" if left else "_false"
        _ = model.set_params(n_jobs=1)
        result.add("serial" + suffix, model.fit_transform(X, copy_metadata=flags))
        _ = model.set_params(n_jobs=2)
        result.add("parallel" + suffix, model.fit_transform(X, copy_metadata=flags))
        var labeled = model.fit_transform_table(X, copy_metadata=flags)
        assert_equal(labeled.schema().names, ["left__x0", "remainder__x1"])
        result.add("labeled" + suffix, labeled.values())
        var adapter = model.copy().as_table_transformer()
        _ = adapter.fit(named, copy_metadata=flags)
        result.add("adapter_after_fit" + suffix, adapter.transform(named))
        result.add("adapter_dense" + suffix, adapter.fit_transform(named, copy_metadata=flags))
        result.add("adapter_labeled" + suffix, adapter.fit_transform_table(named, copy_metadata=flags).values())
        var selected = adapter.fit_transform_output(named, copy_metadata=flags)
        result.add("adapter_default" + suffix, selected[Dense])
        selected = adapter.set_output(transform="table").fit_transform_output(named, copy_metadata=flags)
        assert_equal(selected[Table].schema().names, ["left__left", "remainder__right"])
        result.add("adapter_selected" + suffix, selected[Table].values())
        flags["final_copy"] = left
        result.add("pipeline_positional" + suffix, positional_pipeline.fit_transform(X, metadata=flags))
        result.add("pipeline_named" + suffix, table_pipeline.fit_transform(named, metadata=flags))
        result.add("joint_pipeline_positional" + suffix, positional_pipeline.fit_transform(
            X, metadata=weight_metadata, copy_metadata=flags,
        ))
        result.add("joint_pipeline_named" + suffix, table_pipeline.fit_transform(
            named, metadata=weight_metadata, copy_metadata=flags,
        ))
        _ = table_pipeline.fit(named, metadata={"left_copy": left, "right_copy": not left})
        result.add("pipeline_named_after_fit" + suffix, table_pipeline.transform(named))
    assert_equal(backing.unsafe_get(4), input_before.unsafe_get(4))
    assert_equal(backing.unsafe_get(6), input_before.unsafe_get(6))
    with assert_raises(contains="unexpected metadata keys"):
        _ = positional_pipeline.fit_transform(X, metadata={"extra": False})
    var too_narrow = zeros[dtype](Shape(2, 1))
    result.add("empty_remainder", model.fit_transform(too_narrow, copy_metadata={"right_copy": False}))
    with assert_raises(contains="TypeError"):
        _ = model.fit(X, copy_metadata={"extra": False})
    assert_equal(model.get_n_features_in(), 1)
    _ = model.set_params(remainder_params=MetadataRequest["copy"]())
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.fit_transform(too_narrow, copy_metadata={"copy": False})
    assert_equal(model.get_n_features_in(), 1)
    var direct = ColumnTransformer(EndColumns[dtype](), remainder=scale^)
    with assert_raises(contains="TypeError"):
        _ = direct.fit_transform(X, copy_metadata={"unused_copy": False})
    assert_false(direct.__sklearn_is_fitted__())
    result.emit()


def check_supervised_training_metadata[dtype: DType]() raises:
    comptime Dense = NDArray[dtype]
    var X = zeros[dtype](Shape(2, 1))
    var y = zeros[dtype](Shape(2))
    y.unsafe_set(1, 8)
    var weights = zeros[dtype](Shape(2))
    weights.unsafe_set(0, 1)
    weights.unsafe_set(1, 3)
    var request = MetadataRequest["copy"]()
    request.set("train_copy")
    var scale = StandardScaler[dtype]()
    _ = scale.set_fit_request(sample_weight="scale_weight")
    var branch = make_pipeline(CopyProbe[dtype](request^), scale^)
    var columns = ColumnTransformer(
        ColumnEntry[type_of(branch), dtype]("left", branch^, [0]),
    )
    var model = IsotonicRegression[dtype]()
    _ = model.set_fit_request(sample_weight="model_weight")
    var positional = make_pipeline(Passthrough[Dense](), columns.copy(), model.copy())
    var named = make_pipeline(columns^.as_table_transformer(), model^)
    var table = ColumnTable[dtype](X.copy(), ["left"])
    var metadata = {"scale_weight": weights.copy(), "model_weight": weights^}
    var flags = {"train_copy": False}
    var result = ResultLine("supervised_training_metadata_" + String(dtype))

    result.add("positional", positional.fit(X, y, metadata=metadata, copy_metadata=flags).predict(X))
    var fitted_branch = positional.estimator.transformer.named_transformers_[type_of(branch)]("left")
    result.add("branch_mean", fitted_branch.estimator.mean_.value())
    flags["train_copy"] = True
    result.add("named", named.fit(table, y, metadata=metadata, copy_metadata=flags).predict(table))
    var invalid = metadata.copy()
    invalid["unexpected"] = metadata["scale_weight"].copy()
    flags["train_copy"] = False
    with assert_raises(contains="unexpected metadata keys"):
        _ = named.fit(table, y, metadata=invalid, copy_metadata=flags)
    with assert_raises(contains="unexpected metadata keys"):
        _ = named.fit(table, y, metadata=metadata, copy_metadata={"unexpected": True})
    result.add("after_invalid_refits", named.predict(table))
    result.add("empty_copy", named.fit(table, y, metadata=metadata, copy_metadata={}).predict(table))
    result.add("empty_weights", named.fit(table, y, metadata={}, copy_metadata=flags).predict(table))
    assert_equal(X.item(1), Scalar[dtype](0))
    result.emit()


def table(
    counts: List[Int64], ages: List[Float64], colors: List[Optional[String]],
    count_first: Bool,
) raises -> ColumnTable[]:
    var age = zeros[DType.float64](Shape(len(ages), 1))
    var backing = zeros[DType.int64](Shape(2 * len(counts)))
    for row in range(len(ages)):
        age.unsafe_set(row, ages[row])
        backing.unsafe_set(backing.size - 1 - 2 * row, counts[row])
    var count = backing.view_with_layout(
        Shape(len(counts)), NDArrayStrides(-2), backing.size - 1,
    )
    var result = ColumnTable(age, ["age"])
    result.add_categorical("color", categorical_column(colors))
    result.add_numeric("count", count, position=0 if count_first else 2)
    backing.unsafe_set(backing.size - 1, 999)
    return result^


def main() raises:
    check_positional_output()
    check_positional_fit_weights()
    check_pipeline_branch_copy()
    check_training_copy[DType.float32]()
    check_training_copy[DType.float64]()
    check_supervised_training_metadata[DType.float32]()
    check_supervised_training_metadata[DType.float64]()
    var train = table(
        [-4, 0, 7, 0, 13], [10.0, nan[DType.float64](), 30.0, 40.0, 20.0],
        ["red", "blue", "red", "amber", "blue"], True,
    )
    var test = table(
        [0, -4, 9007199254740993], [35.0, nan[DType.float64](), 15.0],
        ["green", None, "red"], False,
    )
    var numeric_kinds: List[String] = ["number"]
    var category_kinds: List[String] = ["category"]
    var number = make_column_selector(dtype_include=numeric_kinds.copy())
    var category = make_column_selector(dtype_include=category_kinds^)
    assert_equal(train.schema().dtypes, ["int64", "float64", "category"])
    assert_equal(number(train).names, ["count", "age"])
    for kind in ["int", "int64", "integer", "signedinteger"]:
        var kinds: List[String] = [kind]
        assert_equal(make_column_selector(dtype_include=kinds^)(train).names, ["count"])
    var floats: List[String] = ["floating"]
    var unsigned: List[String] = ["unsignedinteger"]
    var integers: List[String] = ["integer"]
    assert_equal(make_column_selector(dtype_include=floats^)(train).names, ["age"])
    assert_equal(make_column_selector(dtype_include=unsigned^)(train).names, List[String]())
    assert_equal(
        make_column_selector(dtype_include=numeric_kinds^, dtype_exclude=integers^)(train).names,
        ["age"],
    )
    with assert_raises(contains="rank-1"):
        train.add_numeric("invalid", zeros[DType.int64](Shape(5, 1)))
    with assert_raises(contains="same number of rows"):
        train.add_numeric("invalid", zeros[DType.int64](Shape(3)))
    assert_equal(train.schema().names, ["count", "age", "color"])

    var scaler = StandardScaler()
    _ = scaler.set_transform_request(copy="scale_copy").set_fit_request(sample_weight="scale_weight")
    var remainder = StandardScaler()
    _ = remainder.set_transform_request(copy="remainder_copy").set_fit_request(sample_weight=False)
    var training_copy = MetadataRequest["copy"]()
    training_copy.set("train_copy")
    var model = ColumnTransformer(
        ColumnEntry(
            "num",
            make_pipeline(CopyProbe[DType.float64](training_copy^), SimpleImputer(strategy="median"), scaler^),
            number^,
        ),
        ColumnEntry("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), category^),
        remainder=remainder^,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_output(test)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(test, metadata={"scale_copy": False})
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_table(test, metadata={"scale_copy": False})
    var result = ResultLine("mixed_integer_columns")
    comptime Dense = NDArray[DType.float64]
    comptime Table = ColumnTable[DType.float64]
    assert_true(model.fit_transform_output(train).isa[Dense]())
    var fitted = model.set_output(transform="table").fit_transform_output(train)
    assert_true(fitted.isa[Table]())
    ref training = fitted[Table]
    assert_equal(training.schema().names, model.get_feature_names_out())
    assert_equal(training.schema().dtypes, ["float64", "float64", "float64", "float64", "float64"])
    assert_equal(training.rows(), train.rows())
    result.add("fit", training.values())
    var selected = model.set_output(transform=None).transform_output(test)
    assert_true(selected.isa[Table]())
    assert_equal(selected[Table].schema().names, training.schema().names)
    assert_equal(selected[Table].rows(), test.rows())
    result.add("transform", selected[Table].values())
    result.add("typed_array", model.transform(test))
    result.add("routed_false", model.transform(test, metadata={"scale_copy": False}))
    var routed_table = model.transform_table(test, metadata={"scale_copy": False})
    assert_equal(routed_table.schema().names, training.schema().names)
    assert_equal(routed_table.schema().dtypes, training.schema().dtypes)
    assert_equal(routed_table.rows(), test.rows())
    result.add("routed_table", routed_table.values())
    with assert_raises(contains="TypeError"):
        _ = model.transform(test, metadata={"scale_copy": False, "extra": True})
    with assert_raises(contains="TypeError"):
        _ = model.transform_output(test, metadata={"copy": False})
    _ = model.set_params(n_jobs=2)
    result.add("routed_parallel", model.transform(test, metadata={"scale_copy": True}))
    result.add("routed_unused_remainder", model.transform(test, metadata={"remainder_copy": False}))
    var routed_selected = model.transform_output(
        test, metadata={"scale_copy": True, "remainder_copy": False},
    )
    assert_equal(routed_selected[Table].schema().names, training.schema().names)
    result.add("routed_selected", routed_selected[Table].values())
    _ = model.set_params(n_jobs=1)
    assert_equal(len(model.transformers_()), 2)
    with assert_raises(contains="not a valid transformer name"):
        _ = model.named_transformers_[StandardScaler[]]("remainder")
    var unset_remainder = clone(model)
    _ = unset_remainder.set_params(remainder=StandardScaler()).fit(train)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset_remainder.transform(test, metadata={"copy": False})
    _ = unset_remainder.set_params(remainder="drop")
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset_remainder.transform(test, metadata={"copy": False})
    _ = unset_remainder.fit(train)
    with assert_raises(contains="TypeError"):
        _ = unset_remainder.transform(test, metadata={"copy": False})
    for mode in ["pandas", "polars", "unknown"]:
        with assert_raises(contains=mode):
            _ = model.set_output(transform=mode)
        assert_true(model.transform_output(test).isa[Table]())
    var float_test = ColumnTable(zeros[DType.float64](Shape(3, 0)), [])
    var count = zeros[DType.float64](Shape(3))
    count.unsafe_set(1, -4)
    # The Int64 test value rounds to 2**53 at the Float64 branch boundary.
    count.unsafe_set(2, 9007199254740992.0)
    var age = zeros[DType.float64](Shape(3))
    age.unsafe_set(0, 35)
    age.unsafe_set(1, nan[DType.float64]())
    age.unsafe_set(2, 15)
    float_test.add_numeric("count", count)
    float_test.add_numeric("age", age)
    float_test.add_categorical("color", test.categorical_columns([1])[0])
    result.add("after_dtype_change", model.transform(float_test))
    var invalid = ColumnTable(zeros[DType.float64](Shape(3, 1)), ["age"])
    invalid.add_numeric("count", zeros[DType.int64](Shape(3)))
    invalid.add_numeric("color", zeros[DType.int64](Shape(3)))
    with assert_raises(contains="requires string storage"):
        _ = model.transform(invalid)
    # Keep color selected, but provide a category domain the encoder cannot read.
    var wrong = ColumnTable(zeros[DType.float64](Shape(3, 1)), ["age"])
    wrong.add_numeric("count", zeros[DType.int64](Shape(3)))
    wrong.add_categorical("color", categorical_column(zeros[DType.int64](Shape(3))))
    with assert_raises(contains="different categorical domain"):
        _ = model.fit_transform_output(wrong)
    var accepted_names = model.get_feature_names_out()
    _ = model.set_params(verbose_feature_names_out="duplicate")
    with assert_raises(contains="unique"):
        _ = model.fit_transform_output(test)
    _ = model.set_params(verbose_feature_names_out=True)
    assert_equal(model.get_feature_names_out(), accepted_names)
    result.add("after_failed_refit", model.transform_output(test)[Table].values())
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_true(fresh.fit_transform_output(train).isa[Table]())
    result.add("after_fit", fresh.transform_output(test)[Table].values())
    var adapted = model.copy().as_table_transformer()
    result.add("routed_adapter", adapted.transform(test, metadata={"scale_copy": False}))
    result.add("routed_adapter_table", adapted.transform_table(test, metadata={"scale_copy": False}).values())
    result.add("adapted", selected_output(adapted, test)[Table].values())
    assert_true(adapted.fit_transform_output(train).isa[Table]())
    var reset = adapted.set_output(transform="default").transform_output(test)
    result.add("reset", reset[Dense])
    result.add("routed_adapter_default", adapted.transform_output(test, metadata={"scale_copy": True})[Dense])
    assert_true(model.transform_output(test).isa[Table]())
    var sample_weight = zeros[DType.float64](Shape(train.rows()))
    for row in range(train.rows()):
        sample_weight.unsafe_set(row, Float64(row + 1))
    var training_metadata = {"scale_weight": sample_weight.copy()}
    var weighted = clone(model)
    with assert_raises(contains="unexpected metadata keys"):
        _ = weighted.fit_transform(train, metadata={"sample_weight": sample_weight.copy()})
    assert_false(weighted.__sklearn_is_fitted__())
    result.add("weighted_fit", weighted.fit_transform(train, metadata=training_metadata))
    result.add("weighted_transform", weighted.transform(test))
    var weighted_table = weighted.fit_transform_table(train, metadata=training_metadata)
    assert_equal(weighted_table.schema().names, training.schema().names)
    assert_equal(weighted_table.schema().dtypes, training.schema().dtypes)
    assert_equal(weighted_table.rows(), train.rows())
    result.add("weighted_fit_table", weighted_table.values())
    _ = weighted.set_params(n_jobs=2)
    result.add("weighted_parallel_fit", weighted.fit_transform(train, metadata=training_metadata))
    result.add("weighted_parallel_transform", weighted.transform(test))
    var weighted_output = weighted.fit_transform_output(train, metadata=training_metadata)
    assert_equal(weighted_output[Table].schema().names, weighted_table.schema().names)
    result.add("weighted_output_table", weighted_output[Table].values())
    _ = weighted.fit(train, metadata=training_metadata)
    result.add("weighted_after_fit", weighted.transform(test))
    with assert_raises(contains="sample_weight.shape"):
        _ = weighted.fit_transform_output(train, metadata={"scale_weight": zeros[DType.float64](Shape(2))})
    result.add("weighted_after_failed_refit", weighted.transform(test))
    _ = weighted.set_output(transform="default")
    result.add("weighted_output_dense", weighted.fit_transform_output(train, metadata=training_metadata)[Dense])
    var weighted_adapter = clone(weighted).as_table_transformer()
    result.add("weighted_adapter_fit", weighted_adapter.fit_transform(train, metadata=training_metadata))
    var adapter_table = weighted_adapter.fit_transform_table(train, metadata=training_metadata)
    assert_equal(adapter_table.schema().names, weighted_table.schema().names)
    result.add("weighted_adapter_fit_table", adapter_table.values())
    var adapter_dense = weighted_adapter.fit_transform_output(train, metadata=training_metadata)
    result.add("weighted_adapter_output_dense", adapter_dense[Dense])
    var adapter_output = weighted_adapter.set_output(transform="table").fit_transform_output(
        train, metadata=training_metadata,
    )
    assert_equal(adapter_output[Table].schema().names, weighted_table.schema().names)
    result.add("weighted_adapter_output_table", adapter_output[Table].values())
    _ = weighted_adapter.fit(train, metadata=training_metadata)
    result.add("weighted_adapter_after_fit", weighted_adapter.transform(test))

    var joint_copy = {"train_copy": False}
    result.add("joint_columns_dense", weighted.fit_transform(
        train, metadata=training_metadata, copy_metadata=joint_copy,
    ))
    var joint_output = weighted_adapter.fit_transform_output(
        train, metadata=training_metadata, copy_metadata=joint_copy,
    )
    assert_equal(joint_output[Table].schema().names, weighted_table.schema().names)
    assert_equal(joint_output[Table].schema().dtypes, weighted_table.schema().dtypes)
    result.add("joint_columns_table", joint_output[Table].values())
    _ = weighted_adapter.fit(train, metadata=training_metadata, copy_metadata=joint_copy)
    result.add("joint_columns_after_fit", weighted_adapter.transform(test))
    with assert_raises(contains="unexpected metadata keys"):
        _ = weighted_adapter.fit(train, metadata=training_metadata, copy_metadata={"extra": False})
    with assert_raises(contains="unexpected metadata keys"):
        _ = weighted_adapter.fit(train, metadata={"extra": sample_weight.copy()}, copy_metadata=joint_copy)
    result.add("joint_columns_after_invalid_refit", weighted_adapter.transform(test))

    var terminal = StandardScaler(with_mean=False, with_std=False)
    _ = terminal.set_fit_request(sample_weight="terminal_weight")
    var pipeline = make_pipeline(clone(weighted_adapter), terminal^)
    var pipeline_metadata = training_metadata.copy()
    pipeline_metadata["terminal_weight"] = sample_weight.copy()
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipeline.fit_transform(train, metadata={"other": sample_weight.copy()})
    assert_false(pipeline.__sklearn_is_fitted__())
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipeline.fit_transform(train, metadata=pipeline_metadata, copy_metadata={"extra": False})
    assert_false(pipeline.transformer.__sklearn_is_fitted__())
    assert_false(pipeline.estimator.__sklearn_is_fitted__())
    result.add("joint_pipeline_fit", pipeline.fit_transform(
        train, metadata=pipeline_metadata, copy_metadata=joint_copy,
    ))
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipeline.fit_transform(
            train, metadata={"other": sample_weight.copy()}, copy_metadata=joint_copy,
        )
    result.add("joint_pipeline_after_invalid_refit", pipeline.transform(test))
    result.add("joint_pipeline_no_copy", pipeline.fit_transform(
        train, metadata=pipeline_metadata, copy_metadata={},
    ))
    result.add("joint_pipeline_no_weights", pipeline.fit_transform(
        train, metadata={}, copy_metadata=joint_copy,
    ))
    result.add("weighted_pipeline_fit", pipeline.fit_transform(train, metadata=pipeline_metadata))
    result.add("weighted_pipeline_transform", pipeline.transform(test))
    _ = pipeline.fit(train, metadata=pipeline_metadata)
    result.add("weighted_pipeline_after_fit", pipeline.transform(test))
    with assert_raises(contains="sample_weight.shape"):
        _ = pipeline.fit_transform(train, metadata={"terminal_weight": zeros[DType.float64](Shape(2))})
    var terminal_only = {"terminal_weight": sample_weight.copy()}
    result.add("terminal_only_pipeline_fit", pipeline.fit_transform(train, metadata=terminal_only))

    result.add("copy_pipeline_fit_true", pipeline.fit_transform(train, metadata={"train_copy": True}))
    result.add("copy_pipeline_fit_false", pipeline.fit_transform(train, metadata={"train_copy": False}))
    _ = pipeline.fit(train, metadata={"train_copy": True})
    result.add("copy_pipeline_after_fit", pipeline.transform(test))
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipeline.fit(train, metadata={"train_copy": False, "extra": True})
    result.add("copy_pipeline_after_failed_refit", pipeline.transform(test))

    result.emit()
    for name in model.get_feature_names_out():
        print(String("name|", name))
    ref spans = model.output_indices_.value()
    for name in ["num", "cat", "remainder"]:
        ref span = spans[name]
        print(String("span|", name, "|", span.start, "|", span.stop))
