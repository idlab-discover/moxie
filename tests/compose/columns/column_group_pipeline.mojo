"""Train a Ridge pipeline on cross-fitted features from a mixed ColumnTable."""
from mixed_integer_columns import table
from moxie.base import clone
from moxie.compose import ColumnEntry, ColumnTransformer, make_column_selector
from moxie.impute import SimpleImputer
from moxie.linear_model import Ridge
from moxie.model_selection import GroupKFold, SplitLabels
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from numojo import Shape, zeros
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
    var groups: List[String] = ["g0", "g0", "g1", "g1", "g2", "g2"]
    var metadata = {"groups": SplitLabels(groups)}
    var wrong_size: List[String] = ["g0", "g1"]
    var invalid = {"groups": SplitLabels(wrong_size)}
    var unexpected = metadata.copy()
    unexpected["unknown"] = metadata["groups"].copy()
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
    var model = make_pipeline(columns^.as_table_transformer(), Ridge())
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = model.fit(train, y, groups_metadata=unexpected)
    assert_false(model.__sklearn_is_fitted__())
    _ = model.fit(train, y, groups_metadata=metadata)
    var result = ResultLine("column_group_pipeline")
    result.add("prediction", model.predict(test))
    result.add("training_inference", model.transformer.transform(train))
    result.add("coefficients", model.estimator.coef_)
    for name in model.transformer.get_feature_names_out():
        print("name|" + name)
    ref spans = model.transformer.columns.output_indices_.value()
    for name in ["num", "onehot", "target", "remainder"]:
        print("span|" + name + "|" + String(spans[name].start) + "|" + String(spans[name].stop))

    with assert_raises(contains="expected a rank-one array of matching length"):
        _ = model.fit(train, y, groups_metadata=invalid)
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = model.fit(train, y, groups_metadata=unexpected)
    result.add("after_invalid", model.predict(test))
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.fit(train, y, groups_metadata=metadata)
    result.add("clone", fresh.predict(test))
    for row in range(y.size):
        y.unsafe_set(row, y.unsafe_get(row) * 2.0)
    _ = model.fit(train, y, groups_metadata=metadata)
    result.add("refit", model.predict(test))
    assert_equal(model.n_features_in_(), 3)
    result.emit()
