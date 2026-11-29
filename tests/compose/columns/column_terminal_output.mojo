"""Routed projection into labeled and configurable pipeline outputs."""
from column_copy_probe import CopyProbe
from mixed_integer_columns import table
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer, make_column_selector
from moxie.impute import SimpleImputer
from moxie.metadata_routing import MetadataRequest
from moxie.pipeline import Passthrough, make_pipeline
from moxie.preprocessing import OneHotEncoder, StandardScaler
from numojo import NDArray, Shape, zeros
from parity_io import ResultLine
from std.math import nan
from std.testing import assert_equal, assert_false, assert_raises

comptime Dense = NDArray[DType.float64]
comptime Table = ColumnTable[DType.float64]


def probe() raises -> CopyProbe[DType.float64]:
    var request = MetadataRequest["copy"]()
    request.set("branch_copy")
    return CopyProbe[DType.float64](request^)


def check_positional() raises:
    var X = zeros[DType.float64](Shape(3, 1))
    var scaler = StandardScaler[DType.float64](with_std=False)
    _ = scaler.set_fit_request(sample_weight="branch_weight")
    var columns = ColumnTransformer(ColumnEntry("num", make_pipeline(scaler^, probe()), [0]))
    var pipe = make_pipeline(Passthrough[Dense](), columns^)
    var trained = pipe.fit_transform_table(X, metadata={"branch_copy": False})
    assert_equal(trained.schema().names, ["num__x0"])
    assert_equal(trained.values().unsafe_get(1), -10.0)
    var fitted = pipe.fit_transform_output(X, metadata={"branch_copy": True})
    assert_equal(fitted[Dense].unsafe_get(1), 10.0)
    var labeled = pipe.transform_table(X, metadata={"branch_copy": True})
    assert_equal(labeled.schema().names, ["num__x0"])
    assert_equal(labeled.values().unsafe_get(1), 10.0)
    var output = pipe.transform_output_inplace(X, metadata={"branch_copy": False})
    assert_equal(output[Dense].unsafe_get(1), -10.0)
    assert_equal(X.unsafe_get(1), 0.0)
    X.unsafe_set(2, 4.0)
    var weights = zeros[DType.float64](Shape(3))
    weights.unsafe_set(0, 1.0)
    weights.unsafe_set(1, 1.0)
    weights.unsafe_set(2, 2.0)
    var metadata = {"branch_weight": weights^}
    var weighted = pipe.fit_transform_table(X, metadata=metadata)
    assert_equal(weighted.schema().names, ["num__x0"])
    assert_equal(weighted.values().item(0, 0), -2.0)
    assert_equal(weighted.values().item(2, 0), 2.0)
    var joint = pipe.fit_transform_output(X, metadata=metadata, copy_metadata={"branch_copy": False})
    assert_equal(joint[Dense].item(0, 0), -2.0)
    assert_equal(joint[Dense].item(1, 0), -10.0)
    assert_equal(X.item(2, 0), 4.0)


def main() raises:
    check_positional()
    var train = table(
        [-4, 0, 7, 0, 13], [10.0, nan[DType.float64](), 30.0, 40.0, 20.0],
        ["red", "blue", "red", "amber", "blue"], True,
    )
    var test = table([0, -4, 13], [35.0, nan[DType.float64](), 15.0], ["green", None, "red"], False)
    var numeric: List[String] = ["number"]
    var categorical: List[String] = ["category"]
    var scaler = StandardScaler[DType.float64]()
    _ = scaler.set_fit_request(sample_weight="branch_weight")
    var columns = ColumnTransformer(
        ColumnEntry(
            "num", make_pipeline(SimpleImputer(strategy="median"), scaler^, probe()),
            make_column_selector(dtype_include=numeric^),
        ),
        ColumnEntry(
            "cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
            make_column_selector(dtype_include=categorical^),
        ),
        n_jobs=2,
    ).as_table_transformer()
    var pipe = make_pipeline(Passthrough[Table, Dense](), columns^)
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_output(test, metadata={"branch_copy": True})
    var weights = zeros[DType.float64](Shape(5))
    for row in range(5):
        weights.unsafe_set(row, Float64(row + 1))
    var metadata = {"branch_weight": weights.copy()}
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = pipe.fit_transform_table(train, metadata={"unknown_weight": weights^}, copy_metadata={"branch_copy": True})
    with assert_raises(contains="Pipeline.fit_transform_output got unexpected metadata keys"):
        _ = pipe.fit_transform_output(train, metadata=metadata, copy_metadata={"unknown_copy": False})
    assert_false(pipe.estimator.__sklearn_is_fitted__())
    _ = pipe.fit(train)
    with assert_raises(contains="TypeError"):
        _ = pipe.transform_table(test, metadata={"branch_copy": True, "unknown": False})
    var result = ResultLine("column_terminal_output")
    result.add("default_false", pipe.transform_output(test, metadata={"branch_copy": False})[Dense])
    result.add("explicit_true", pipe.transform_table(test, metadata={"branch_copy": True}).values())
    _ = pipe.set_output(transform="table")
    var output = pipe.transform_output_inplace(test, metadata={"branch_copy": False})
    var labeled = pipe.transform_table_inplace(test, metadata={"branch_copy": True})
    var names = pipe.get_feature_names_out()
    assert_equal(output[Table].schema().names, names)
    assert_equal(labeled.schema().names, names)
    assert_equal(output[Table].rows(), test.rows())
    assert_equal(test.schema().names, ["age", "color", "count"])
    result.add("configured_false", output[Table].values())
    result.add("explicit_true_mutable", labeled.values())
    result.add("unrouted", pipe.transform_output(test, metadata={})[Table].values())
    _ = pipe.set_output(transform="default")
    var dense_training = pipe.fit_transform_output(train, metadata={"branch_copy": False})
    result.add("train_default_false", dense_training[Dense])
    var labeled_training = pipe.fit_transform_table(train, metadata={"branch_copy": True})
    assert_equal(labeled_training.schema().names, names)
    assert_equal(labeled_training.rows(), train.rows())
    result.add("train_explicit_true", labeled_training.values())
    _ = pipe.set_output(transform="table")
    var selected_training = pipe.fit_transform_output(train, metadata={"branch_copy": False})
    assert_equal(selected_training[Table].schema().names, names)
    assert_equal(selected_training[Table].rows(), train.rows())
    result.add("train_configured_false", selected_training[Table].values())
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = pipe.fit_transform_table(train, metadata={"branch_copy": True, "unknown": False})
    result.add("after_invalid_training", pipe.transform_output(test)[Table].values())
    var weighted_training = pipe.fit_transform_table(train, metadata=metadata)
    var joint_training = pipe.fit_transform_table(train, metadata=metadata, copy_metadata={"branch_copy": True})
    var joint_output = pipe.fit_transform_output(train, metadata=metadata, copy_metadata={"branch_copy": False})
    for schema in [weighted_training.schema(), joint_training.schema(), joint_output[Table].schema()]:
        assert_equal(schema.names, names)
    assert_equal(weighted_training.rows(), train.rows())
    assert_equal(joint_training.rows(), train.rows())
    assert_equal(joint_output[Table].rows(), train.rows())
    result.add("weighted_table", weighted_training.values())
    result.add("weighted_table_true", joint_training.values())
    result.add("weighted_configured_false", joint_output[Table].values())
    result.add("after_weighted_fit", pipe.transform_output(test)[Table].values())
    _ = pipe.set_output(transform="default")
    result.add("weighted_default", pipe.fit_transform_output(train, metadata=metadata)[Dense])
    assert_equal(train.schema().names, ["count", "age", "color"])
    result.emit()
    for name in names:
        print(String("name|", name))
