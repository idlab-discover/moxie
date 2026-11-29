"""Project grouped mixed-table training features through a transformer-only pipeline."""
from mixed_integer_columns import table
from moxie.base import clone
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer, make_column_selector
from moxie.impute import SimpleImputer
from moxie.model_selection import GroupKFold, SplitLabels
from moxie.pipeline import Passthrough, make_pipeline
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
    var unexpected = {"unknown": metadata["groups"].copy()}
    var wrong_size: List[String] = ["g0", "g1"]
    var invalid = {"groups": SplitLabels(wrong_size)}
    var numbers: List[String] = ["number"]
    var color: List[String] = ["color"]
    var columns = ColumnTransformer(
        ColumnEntry(
            "num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
            make_column_selector(dtype_include=numbers^),
        ),
        ColumnEntry("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), color.copy()),
        ColumnEntry("target", TargetEncoder(target_type="continuous", cv=GroupKFold(3), smooth=1.0), color^),
        n_jobs=2,
    )
    var pipe = make_pipeline(
        Passthrough[Table, Dense](), Passthrough[Table, Dense](), columns^.as_table_transformer(),
    )
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = pipe.fit_transform_table(train, target, groups_metadata=unexpected)
    with assert_raises(contains="TargetEncoder requires y"):
        _ = pipe.fit_transform_output(train, groups_metadata=metadata)
    assert_false(pipe.__sklearn_is_fitted__())

    var result = ResultLine("column_group_projection_pipeline")
    var labeled = pipe.fit_transform_table(train, target, groups_metadata=metadata)
    var names = labeled.schema().names.copy()
    assert_equal(labeled.rows(), train.rows())
    assert_equal(labeled.schema().dtypes, ["float64", "float64", "float64", "float64", "float64", "float64"])
    assert_equal(names, pipe.get_feature_names_out())
    for name in names:
        print("name|" + name)
    ref spans = pipe.estimator.estimator.columns.output_indices_.value()
    for name in ["num", "onehot", "target", "remainder"]:
        print("span|" + name + "|" + String(spans[name].start) + "|" + String(spans[name].stop))
    result.add("labeled", labeled.values())
    result.add("inference", pipe.transform(test))
    result.add("training_inference", pipe.transform(train))
    with assert_raises(contains="Pipeline.fit_transform_output got unexpected metadata keys"):
        _ = pipe.fit_transform_output(train, target, groups_metadata=unexpected)
    with assert_raises(contains="expected a rank-one array of matching length"):
        _ = pipe.fit_transform_table(train, target, groups_metadata=invalid)
    result.add("after_invalid", pipe.transform(test))
    result.add("default", pipe.fit_transform_output(train, target, groups_metadata=metadata)[Dense])
    _ = pipe.set_output(transform="table")
    var selected = pipe.fit_transform_output(train, target, groups_metadata=metadata)
    assert_equal(selected[Table].schema().names, names)
    result.add("configured", selected[Table].values())
    result.add("dense", pipe.fit_transform(train, target, groups_metadata=metadata))
    var fresh = clone(pipe)
    assert_false(fresh.__sklearn_is_fitted__())
    var cloned = fresh.fit_transform_output(train, target, groups_metadata=metadata)
    assert_equal(cloned[Table].schema().names, names)
    result.add("clone", cloned[Table].values())

    var terminal_fit = clone(pipe)
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = terminal_fit.fit(train, target, groups_metadata=unexpected)
    with assert_raises(contains="TargetEncoder requires y"):
        _ = terminal_fit.fit(train, groups_metadata=metadata)
    assert_false(terminal_fit.__sklearn_is_fitted__())
    result.add("terminal_fit", terminal_fit.fit(train, target, groups_metadata=metadata).transform(test))
    assert_equal(terminal_fit.get_feature_names_out(), names)

    var prefix_pipe = make_pipeline(clone(pipe), StandardScaler())
    with assert_raises(contains="Pipeline.fit_transform got unexpected metadata keys"):
        _ = prefix_pipe.fit_transform(train, target, groups_metadata=unexpected)
    assert_false(prefix_pipe.__sklearn_is_fitted__())
    result.add("prefix_dense", prefix_pipe.fit_transform(train, target, groups_metadata=metadata))
    result.add("prefix_inference", prefix_pipe.transform(test))
    assert_equal(prefix_pipe.get_feature_names_out(), names)
    var prefix_labeled = prefix_pipe.fit_transform_table(train, target, groups_metadata=metadata)
    var positional_names: List[String] = ["x0", "x1", "x2", "x3", "x4", "x5"]
    assert_equal(prefix_labeled.schema().names, positional_names)
    result.add("prefix_labeled", prefix_labeled.values())
    result.add(
        "prefix_default",
        prefix_pipe.fit_transform_output(train, target, groups_metadata=metadata)[Dense],
    )
    _ = prefix_pipe.set_output(transform="table")
    var prefix_selected = prefix_pipe.fit_transform_output(train, target, groups_metadata=metadata)
    assert_equal(prefix_selected[Table].schema().names, positional_names)
    result.add("prefix_configured", prefix_selected[Table].values())
    with assert_raises(contains="expected a rank-one array of matching length"):
        _ = prefix_pipe.fit_transform_table(train, target, groups_metadata=invalid)
    result.add("prefix_after_invalid", prefix_pipe.transform(test))
    var prefix_fit = clone(prefix_pipe)
    result.add("prefix_fit", prefix_fit.fit(train, target, groups_metadata=metadata).transform(test))
    with assert_raises(contains="expected a rank-one array of matching length"):
        _ = prefix_fit.fit(train, target, groups_metadata=invalid)
    result.add("prefix_fit_after_invalid", prefix_fit.transform(test))
    result.emit()
