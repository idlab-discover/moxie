from column_copy_probe import CopyProbe, selected_output
from moxie.base import clone
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer, EndColumns
from moxie.isotonic import IsotonicRegression
from moxie.metadata_routing import MetadataRequest
from moxie.pipeline import Passthrough, make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArray, NDArrayStrides, Shape, zeros
from parity_io import ResultLine
from std.testing import assert_almost_equal, assert_equal, assert_false, assert_raises, assert_true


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

    var target = Optional[Dense](y^)
    var projection = ResultLine("supervised_training_projection_" + String(dtype))
    projection.add(
        "positional", positional.fit_transform(X, target, metadata=metadata, copy_metadata=flags),
    )
    fitted_branch = positional.estimator.transformer.named_transformers_[type_of(branch)]("left")
    projection.add("branch_mean", fitted_branch.estimator.mean_.value())
    flags["train_copy"] = True
    projection.add("named", named.fit_transform(table, target, metadata=metadata, copy_metadata=flags))
    flags["train_copy"] = False
    with assert_raises(contains="unexpected metadata keys"):
        _ = named.fit_transform(table, target, metadata=invalid, copy_metadata=flags)
    with assert_raises(contains="unexpected metadata keys"):
        _ = named.fit_transform(table, target, metadata=metadata, copy_metadata={"unexpected": True})
    with assert_raises(contains="requires y"):
        _ = named.fit_transform(table, metadata=metadata, copy_metadata=flags)
    projection.add("after_invalid_refits", named.predict(table))
    projection.add("empty_copy", named.fit_transform(table, target, metadata=metadata, copy_metadata={}))
    projection.add("empty_weights", named.fit_transform(table, target, metadata={}, copy_metadata=flags))
    assert_equal(X.item(1), Scalar[dtype](0))
    projection.emit()
