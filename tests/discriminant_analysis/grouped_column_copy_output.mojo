"""Labeled and configured LDA training with three routed metadata types."""

from numojo import Shape, zeros
from std.testing import assert_equal, assert_false, assert_raises

from moxie.compose import ColumnEntry, ColumnTransformer
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.metadata_routing import MetadataRequest
from moxie.model_selection import GroupKFold, SplitLabels
from moxie.pipeline import Passthrough, Pipeline, make_pipeline
from moxie.preprocessing import StandardScaler, TargetEncoder

from column_copy_probe import CopyProbe
from composition import same
from grouped_column_training import Dense, Table, binary_target, emit, table


def main() raises:
    var train = table(
        [1., 4., 2., 3., 9., 4., 2., 5., 3., 7., 4., 2., 6., 3., 9., 2., 4., 3.],
        ["a", "b", "c", "a", "b", "c", "a", "b", "c",
         "a", "b", "c", "a", "b", "c", "a", "b", "c"],
    )
    var y: List[String] = [
        "no", "yes", "no", "no", "yes", "yes", "no", "yes", "yes",
        "yes", "yes", "no", "no", "no", "yes", "no", "yes", "no",
    ]
    var groups = List[String]()
    var signal_weights = zeros[DType.float64](Shape(len(y)))
    var training_weights = zeros[DType.float64](Shape(len(y)))
    for row in range(len(y)):
        groups.append(String(row // 3))
        signal_weights.unsafe_set(row, Float64(1 + row % 5))
        training_weights.unsafe_set(row, Float64(1 + row % 7))
    var group_metadata = {"groups": SplitLabels(groups^)}
    var weight_metadata = {
        "signal_weight": signal_weights.copy(), "training_weight": training_weights.copy(),
    }

    var column_request = MetadataRequest["copy"]()
    column_request.set("column_copy")
    var prefix_request = MetadataRequest["copy"]()
    prefix_request.set("prefix_copy")
    var column_probe = CopyProbe[DType.float64](column_request^)
    var prefix_probe = CopyProbe[DType.float64](prefix_request^)
    var column_scaler = StandardScaler(with_mean=False)
    _ = column_scaler.set_fit_request(sample_weight="signal_weight")
    var columns = ColumnTransformer(
        ColumnEntry("scaled", make_pipeline(column_scaler^, column_probe^), List[String](["signal"])),
        ColumnEntry("encoded", TargetEncoder(cv=GroupKFold(3), smooth=1.0), List[String](["category"])),
    )
    var scaler = StandardScaler()
    _ = scaler.set_fit_request(sample_weight="training_weight")
    var lda = LinearDiscriminantAnalysis[DType.float64, String](n_components=1)
    var pipe = Pipeline(
        Passthrough[Table](),
        Pipeline(
            columns.copy().as_table_transformer(encode_target=binary_target),
            Pipeline(scaler.copy(), Pipeline(prefix_probe.copy(), lda.copy())),
        ),
    )
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = pipe.fit_transform_table(
            train, y.copy(), groups_metadata=group_metadata, metadata=weight_metadata,
            copy_metadata={"column_copy": True, "unused": False},
        )
    with assert_raises(contains="Pipeline.fit_transform_output got unexpected metadata keys"):
        _ = pipe.fit_transform_output(
            train, y.copy(), groups_metadata=group_metadata, metadata=weight_metadata,
            copy_metadata={"prefix_copy": False, "unused": True},
        )
    assert_false(pipe.estimator.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.estimator.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.estimator.estimator.estimator.__sklearn_is_fitted__())

    var original = train._select_numeric([0], False).copy()
    for copy in [False, True]:
        var flags = {"column_copy": copy, "prefix_copy": not copy}
        var cross_fitted = columns.fit_transform(
            train, binary_target(y), groups_metadata=group_metadata,
            metadata={"signal_weight": signal_weights.copy()},
            copy_metadata={"column_copy": copy},
        )
        var scaled = scaler.fit_transform(cross_fitted, sample_weight=training_weights)
        var expected = lda.fit_transform(prefix_probe.transform(scaled, not copy), y.copy())
        var names: List[String] = ["lineardiscriminantanalysis0"]
        _ = pipe.set_output(transform="default")
        var labeled = pipe.fit_transform_table(
            train, y.copy(), groups_metadata=group_metadata, metadata=weight_metadata, copy_metadata=flags,
        )
        assert_equal(labeled.schema().names, names)
        assert_equal(labeled.schema().dtypes, ["float64"])
        same(labeled.values(), expected)
        emit(String("copy_labeled_", Int(copy)), labeled.values())
        var dense = pipe.fit_transform_output(
            train, y.copy(), groups_metadata=group_metadata, metadata=weight_metadata, copy_metadata=flags,
        )
        same(dense[Dense], expected)
        emit(String("copy_selected_dense_", Int(copy)), dense[Dense])
        _ = pipe.set_output(transform="table")
        var configured = pipe.fit_transform_output(
            train, y.copy(), groups_metadata=group_metadata, metadata=weight_metadata, copy_metadata=flags,
        )
        assert_equal(configured[Table].schema().names, names)
        assert_equal(configured[Table].schema().dtypes, ["float64"])
        same(configured[Table].values(), expected)
        emit(String("copy_selected_table_", Int(copy)), configured[Table].values())
        same(pipe.estimator.estimator.transformer.mean_.value(), scaler.mean_.value())
        assert_equal(pipe.estimator.estimator.estimator.estimator.classes_, ["no", "yes"])
    same(train._select_numeric([0], False), original)
    print("PASS: labeled and configured LDA training route group, weight and copy aliases")
