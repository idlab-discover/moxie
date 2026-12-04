"""Int64 features in a mixed numeric pipeline with a categorical branch."""
from column_copy_probe import CopyProbe, selected_output
from moxie.utils._categorical import categorical_column
from moxie.base import clone
from moxie.compose import (
    ColumnEntry, ColumnTable, ColumnTransformer,
    make_column_selector,
)
from moxie.impute import SimpleImputer
from moxie.metadata_routing import MetadataRequest
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OneHotEncoder, StandardScaler
from numojo import NDArray, NDArrayStrides, Shape, zeros
from parity_io import ResultLine
from std.math import nan
from std.testing import assert_equal, assert_false, assert_raises, assert_true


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
