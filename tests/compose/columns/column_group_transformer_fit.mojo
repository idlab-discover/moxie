"""Fit a transformer-only pipeline on cross-fitted mixed-table features."""
from column_copy_probe import CopyProbe
from mixed_integer_columns import table
from moxie.base import clone
from moxie.compose import ColumnEntry, ColumnTransformer, make_column_selector
from moxie.impute import SimpleImputer
from moxie.metadata_routing import MetadataRequest
from moxie.model_selection import GroupKFold, SplitLabels
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from numojo import NDArray, Shape, zeros
from parity_io import ResultLine
from std.math import nan
from std.testing import assert_equal, assert_false, assert_raises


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
    var target = Optional[NDArray[DType.float64]](y^)
    var groups: List[String] = ["g0", "g0", "g1", "g1", "g2", "g2"]
    var metadata = {"groups": SplitLabels(groups)}
    var wrong_size: List[String] = ["g0", "g1"]
    var invalid = {"groups": SplitLabels(wrong_size)}
    var unexpected = metadata.copy()
    unexpected["unknown"] = metadata["groups"].copy()
    var numbers: List[String] = ["number"]
    var color: List[String] = ["color"]
    var scaler = StandardScaler[DType.float64]()
    _ = scaler.set_fit_request(sample_weight="scale_weight")
    var copy_request = MetadataRequest["copy"]()
    copy_request.set("branch_copy")
    var probe = CopyProbe[DType.float64](copy_request^)
    var weights = zeros[DType.float64](Shape(6))
    for row in range(weights.size):
        weights.unsafe_set(row, Float64(row + 1))
    var weight_metadata = {"scale_weight": weights.copy()}
    var columns = ColumnTransformer(
        ColumnEntry(
            "num", make_pipeline(SimpleImputer(strategy="median"), scaler^, probe^),
            make_column_selector(dtype_include=numbers^),
        ),
        ColumnEntry("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), color.copy()),
        ColumnEntry("target", TargetEncoder(target_type="continuous", cv=GroupKFold(3), smooth=1.0), color^),
        n_jobs=2,
    )
    var final_scaler = StandardScaler[DType.float64]()
    _ = final_scaler.set_fit_request(sample_weight="final_weight")
    var pipe = make_pipeline(columns^.as_table_transformer(), final_scaler^)
    var final_weights = zeros[DType.float64](Shape(6))
    for row in range(final_weights.size):
        final_weights.unsafe_set(row, Float64(final_weights.size - row))
    weight_metadata["final_weight"] = final_weights^
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = pipe.fit(train, target, groups_metadata=unexpected, metadata=weight_metadata)
    assert_false(pipe.__sklearn_is_fitted__())

    var result = ResultLine("column_group_transformer_fit")
    result.add("grouped", pipe.fit(train, target, groups_metadata=metadata).transform(test))
    result.add("empty_weights", pipe.fit(
        train, target, groups_metadata=metadata, metadata=Dict[String, NDArray[DType.float64]](),
    ).transform(test))
    result.add("weighted", pipe.fit(
        train, target, groups_metadata=metadata, metadata=weight_metadata,
    ).transform(test))
    result.add("copy_false", pipe.fit(
        train, target, groups_metadata=metadata, metadata=weight_metadata, copy_metadata={"branch_copy": False},
    ).transform(test))
    result.add("copy_true", pipe.fit(
        train, target, groups_metadata=metadata, metadata=weight_metadata, copy_metadata={"branch_copy": True},
    ).transform(test))
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = pipe.fit(
            train, target, groups_metadata=metadata, metadata=weight_metadata, copy_metadata={"unknown_copy": False},
        )
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = pipe.fit(
            train, target, groups_metadata=metadata, metadata={"unknown_weight": weights.copy()},
            copy_metadata={"branch_copy": False},
        )
    with assert_raises(contains="expected a rank-one array of matching length"):
        _ = pipe.fit(
            train, target, groups_metadata=invalid, metadata=weight_metadata, copy_metadata={"branch_copy": False},
        )
    result.add("after_invalid", pipe.transform(test))
    var fresh = clone(pipe)
    assert_false(fresh.__sklearn_is_fitted__())
    result.add("clone", fresh.fit(
        train, target, groups_metadata=metadata, metadata=weight_metadata, copy_metadata={"branch_copy": True},
    ).transform(test))
    assert_equal(fresh.get_feature_names_out(), ["num__count", "num__age", "onehot__color_amber",
                 "onehot__color_blue", "onehot__color_red", "target__color"])
    assert_equal(fresh.n_features_in_(), 3)
    result.emit()
