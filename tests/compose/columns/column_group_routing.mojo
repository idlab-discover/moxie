"""Group-aware target encoding alongside numeric preprocessing and one-hot encoding."""
from column_copy_probe import CopyProbe
from mixed_integer_columns import table
from moxie.base import clone
from moxie.compose import ColumnEntry, ColumnKey, ColumnTable, ColumnTransformer, Columns, make_column_selector
from moxie.impute import SimpleImputer
from moxie.metadata_routing import MetadataRequest
from moxie.model_selection import GroupKFold, SplitLabels
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from numojo import NDArray, Shape, zeros
from parity_io import ResultLine
from std.math import nan
from std.testing import assert_equal, assert_false, assert_raises

comptime Dense = NDArray[DType.float64]
comptime Table = ColumnTable[DType.float64]


def main() raises:
    var train = table(
        [-4, 0, 7, 0, 13, 3], [10.0, nan[DType.float64](), 30.0, 40.0, 20.0, 50.0],
        ["red", "blue", "red", "amber", "blue", "amber"], True,
    )
    var test = table([0, -4, 13], [35.0, nan[DType.float64](), 15.0], ["green", None, "red"], False)
    var y = zeros[DType.float64](Shape(6))
    var targets: List[Float64] = [0.0, 3.0, 5.0, 11.0, 8.0, 2.0]
    for row in range(len(targets)):
        y.unsafe_set(row, targets[row])
    var target = Optional[Dense](y^)
    var groups: List[String] = ["g0", "g0", "g1", "g1", "g2", "g2"]
    var metadata = {"groups": SplitLabels(groups)}
    var unexpected = metadata.copy()
    unexpected["unknown"] = metadata["groups"].copy()
    var wrong_size: List[String] = ["g0", "g1"]
    var invalid = {"groups": SplitLabels(wrong_size)}
    var numeric: List[String] = ["number"]
    var categorical: List[String] = ["category"]
    var color: List[String] = ["color"]
    var scaler = StandardScaler[DType.float64]()
    _ = scaler.set_fit_request(sample_weight="scale_weight")
    var copy_request = MetadataRequest["copy"]()
    copy_request.set("branch_copy")
    var probe = CopyProbe[DType.float64](copy_request^)
    var weights = zeros[DType.float64](Shape(6))
    for row in range(6):
        weights.unsafe_set(row, Float64(row + 1))
    var unknown_weight = {"unknown_weight": weights.copy()}
    var weight_metadata = {"scale_weight": weights^}
    var columns = ColumnTransformer(
        ColumnEntry(
            "num", make_pipeline(SimpleImputer(strategy="median"), scaler^, probe^),
            make_column_selector(dtype_include=numeric^),
        ),
        ColumnEntry(
            "onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
            make_column_selector(dtype_include=categorical^),
        ),
        ColumnEntry(
            "target", TargetEncoder(target_type="continuous", cv=GroupKFold(3), smooth=1.0),
            Columns[DType.float64](ColumnKey(color^)),
        ),
        n_jobs=2,
    )
    with assert_raises(contains="ColumnTransformer.fit got unexpected metadata keys"):
        _ = columns.fit(train, target, groups_metadata=unexpected)
    with assert_raises(contains="TargetEncoder requires y"):
        _ = columns.fit_transform(train, groups_metadata=metadata)
    with assert_raises(contains="groups are required"):
        _ = columns.fit_transform(train, target, groups_metadata=Dict[String, SplitLabels]())
    assert_false(columns.__sklearn_is_fitted__())

    var result = ResultLine("column_group_routing")
    result.add("parallel", columns.fit_transform(train, target, groups_metadata=metadata))
    result.add("inference", columns.transform(test))
    with assert_raises(contains="expected a rank-one array of matching length"):
        _ = columns.fit_transform_output(train, target, groups_metadata=invalid)
    result.add("after_invalid_groups", columns.transform(test))
    ref spans = columns.output_indices_.value()
    for name in ["num", "onehot", "target", "remainder"]:
        print("span|" + name + "|" + String(spans[name].start) + "|" + String(spans[name].stop))

    var serial = clone(columns)
    assert_false(serial.__sklearn_is_fitted__())
    _ = serial.set_params(n_jobs=1)
    var adapter = serial^.as_table_transformer()
    var labeled = adapter.fit_transform_table(train, target, groups_metadata=metadata)
    assert_equal(labeled.rows(), train.rows())
    assert_equal(labeled.schema().names, adapter.get_feature_names_out())
    assert_equal(labeled.schema().dtypes, ["float64", "float64", "float64", "float64", "float64", "float64"])
    for name in labeled.schema().names:
        print("name|" + name)
    result.add("serial", labeled.values())
    result.add("adapter_dense", adapter.fit_transform(train, target, groups_metadata=metadata))
    result.add("default", adapter.fit_transform_output(train, target, groups_metadata=metadata)[Dense])
    var configured = adapter.set_output(transform="table").fit_transform_output(train, target, groups_metadata=metadata)
    assert_equal(configured[Table].schema().names, labeled.schema().names)
    result.add("configured", configured[Table].values())
    _ = adapter.fit(train, target, groups_metadata=metadata)
    result.add("after_fit", adapter.transform(test))
    var joint_dense = columns.fit_transform(
        train, target, groups_metadata=metadata, metadata=weight_metadata, copy_metadata={"branch_copy": False},
    )
    result.add("joint_parallel_false", joint_dense)
    var joint_table = adapter.fit_transform_table(
        train, target, groups_metadata=metadata, metadata=weight_metadata, copy_metadata={"branch_copy": True},
    )
    assert_equal(joint_table.schema().names, labeled.schema().names)
    assert_equal(joint_table.rows(), train.rows())
    result.add("joint_serial_true", joint_table.values())
    var joint_output = adapter.fit_transform_output(
        train, target, groups_metadata=metadata, metadata=weight_metadata, copy_metadata={"branch_copy": False},
    )
    assert_equal(joint_output[Table].schema().names, labeled.schema().names)
    result.add("joint_configured_false", joint_output[Table].values())
    _ = adapter.fit(train, target, groups_metadata=metadata, metadata=weight_metadata, copy_metadata={"branch_copy": True})
    result.add("joint_inference", adapter.transform(test))
    with assert_raises(contains="unexpected metadata keys"):
        _ = adapter.fit_transform_table(
            train, target, groups_metadata=unexpected, metadata=weight_metadata, copy_metadata={"branch_copy": False},
        )
    with assert_raises(contains="unexpected metadata keys"):
        _ = adapter.fit(
            train, target, groups_metadata=metadata, metadata=unknown_weight,
            copy_metadata={"branch_copy": False},
        )
    with assert_raises(contains="unexpected metadata keys"):
        _ = adapter.fit_transform_output(
            train, target, groups_metadata=metadata, metadata=weight_metadata, copy_metadata={"unknown_copy": False},
        )
    result.add("joint_after_invalid", adapter.transform(test))
    result.emit()
