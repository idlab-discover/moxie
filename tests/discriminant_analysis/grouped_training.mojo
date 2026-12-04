"""Cross-fitted categorical encoding with routed row groups before LDA."""

from std.testing import assert_equal, assert_false, assert_raises

from numojo import NDArray

from moxie.utils._categorical import categorical_column
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.model_selection import GroupKFold, KFold, SplitLabels
from moxie.pipeline import Passthrough, Pipeline
from moxie.preprocessing import TargetEncoder
from moxie.preprocessing._label import StringLabels
from moxie.preprocessing._vocabulary import StringKind

from composition import same


def emit(name: String, values: NDArray[DType.float64]) raises:
    for row in range(values.shape[0]):
        print("grouped_training", name, values.item(row, 0))


def main() raises:
    comptime Encoder = TargetEncoder[StringKind, StringLabels]
    comptime LDA = LinearDiscriminantAnalysis[DType.float64, String]
    comptime Table = ColumnTable[DType.float64]
    var categories: List[Optional[String]] = [
        "a", "b", "c", "a", "b", "c", "a", "b", "c",
        "a", "b", "c", "a", "b", "c", "a", "b", "c",
    ]
    var X: Encoder.Input = [categorical_column(categories)]
    var y: List[String] = [
        "no", "yes", "no", "no", "yes", "yes", "no", "yes", "yes",
        "yes", "yes", "no", "no", "no", "yes", "no", "yes", "no",
    ]
    var groups = List[String]()
    for row in range(len(y)):
        groups.append(String(row // 3))
    var metadata = {"groups": SplitLabels(groups)}
    var unexpected = metadata.copy()
    unexpected["unused"] = metadata["groups"].copy()
    var pipe = Pipeline(Encoder(cv=GroupKFold(3), smooth=1.0), LDA(n_components=1))

    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = pipe.fit(X, y, groups_metadata=unexpected)
    with assert_raises(contains="Pipeline.fit_transform got unexpected metadata keys"):
        _ = pipe.fit_transform(X, y.copy(), groups_metadata=unexpected)
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = pipe.fit_transform_table(X, y.copy(), groups_metadata=unexpected)
    with assert_raises(contains="Pipeline.fit_transform_output got unexpected metadata keys"):
        _ = pipe.fit_transform_output(X, y.copy(), groups_metadata=unexpected)
    with assert_raises(contains="supervised pipeline fit_transform requires y"):
        _ = pipe.fit_transform(X, groups_metadata=metadata)
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.__sklearn_is_fitted__())

    var encoder = clone(pipe.transformer)
    var lda = clone(pipe.estimator)
    var encoded = encoder.fit_transform(X, y, groups=metadata["groups"])
    var training = lda.fit_transform(encoded, y.copy())
    var inference = lda.transform(encoder.transform(X))

    _ = pipe.fit(X, y, groups_metadata=metadata)
    same(pipe.transform(X), inference)
    var dense = pipe.fit_transform(X, y.copy(), groups_metadata=metadata)
    var table = pipe.fit_transform_table(X, y.copy(), groups_metadata=metadata)
    var output = pipe.fit_transform_output(X, y.copy(), groups_metadata=metadata)
    var labeled_output = pipe.set_output(transform="table").fit_transform_output(
        X, y.copy(), groups_metadata=metadata,
    )
    same(dense, training)
    same(table.values(), training)
    same(output[NDArray[DType.float64]], training)
    same(labeled_output[Table].values(), training)
    assert_equal(table.schema().names, ["lineardiscriminantanalysis0"])
    assert_equal(labeled_output[Table].schema().names, table.schema().names)
    emit("training", dense)
    emit("inference", inference)

    var fresh = clone(pipe)
    assert_false(fresh.transformer.__sklearn_is_fitted__())
    assert_false(fresh.estimator.__sklearn_is_fitted__())
    var no_metadata = Dict[String, SplitLabels]()
    with assert_raises(contains="groups are required"):
        _ = fresh.fit(X, y, groups_metadata=no_metadata)
    _ = fresh.transformer.set_params(cv=KFold(3))
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = fresh.fit(X, y, groups_metadata=metadata)
    var without_groups = fresh.fit_transform(X, y.copy(), groups_metadata=no_metadata)
    same(without_groups, fresh.fit_transform(X, y.copy()))
    print("PASS: grouped TargetEncoder–LDA fit and training projections")

    var nested = Pipeline(
        Pipeline(Encoder(cv=GroupKFold(3), smooth=1.0), LDA(n_components=1)),
        LDA(n_components=1),
    )
    assert_equal(nested.transformer.get_fit_transform_groups_request().requested_name().value(), "groups")
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = nested.fit(X, y, groups_metadata=unexpected)
    assert_false(nested.transformer.transformer.__sklearn_is_fitted__())
    assert_false(nested.transformer.estimator.__sklearn_is_fitted__())
    assert_false(nested.estimator.__sklearn_is_fitted__())
    with assert_raises(contains="groups are required"):
        _ = nested.fit_transform(X, y.copy(), groups_metadata=no_metadata)
    assert_false(nested.transformer.estimator.__sklearn_is_fitted__())
    assert_false(nested.estimator.__sklearn_is_fitted__())

    var final_lda = clone(nested.estimator)
    var expected_training = final_lda.fit_transform(training, y.copy())
    var expected_inference = final_lda.transform(inference)
    _ = nested.fit(X, y, groups_metadata=metadata)
    var nested_inference = nested.transform(X)
    same(nested_inference, expected_inference)
    var nested_training = nested.fit_transform(X, y.copy(), groups_metadata=metadata)
    same(nested_training, expected_training)
    var nested_table = nested.fit_transform_table(X, y.copy(), groups_metadata=metadata)
    same(nested_table.values(), expected_training)
    var nested_output = nested.fit_transform_output(X, y.copy(), groups_metadata=metadata)
    same(nested_output[NDArray[DType.float64]], expected_training)
    var nested_labeled = nested.set_output(transform="table").fit_transform_output(
        X, y.copy(), groups_metadata=metadata,
    )
    same(nested_labeled[Table].values(), expected_training)
    assert_equal(nested_table.schema().names, ["lineardiscriminantanalysis0"])
    assert_equal(nested_labeled[Table].schema().names, nested_table.schema().names)
    emit("nested_training", nested_training)
    emit("nested_inference", nested_inference)

    _ = nested.transformer.transformer.set_params(cv=KFold(3))
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = nested.fit(X, y, groups_metadata=metadata)
    var nested_without_groups = nested.fit_transform(X, y.copy(), groups_metadata=no_metadata)
    same(nested_without_groups, nested.fit_transform(X, y.copy()))
    print("PASS: nested grouped TargetEncoder–LDA fit and training projections")

    var terminal = Pipeline(
        Passthrough[Encoder.Input, Encoder.Target](),
        Pipeline(Encoder(cv=GroupKFold(3), smooth=1.0), LDA(n_components=1)),
    )
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = terminal.fit(X, y, groups_metadata=unexpected)
    with assert_raises(contains="Pipeline.fit_transform got unexpected metadata keys"):
        _ = terminal.fit_transform(X, y.copy(), groups_metadata=unexpected)
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = terminal.fit_transform_table(X, y.copy(), groups_metadata=unexpected)
    with assert_raises(contains="Pipeline.fit_transform_output got unexpected metadata keys"):
        _ = terminal.fit_transform_output(X, y.copy(), groups_metadata=unexpected)
    with assert_raises(contains="supervised pipeline fit_transform_table requires y"):
        _ = terminal.fit_transform_table(X, groups_metadata=metadata)
    with assert_raises(contains="supervised pipeline fit_transform_output requires y"):
        _ = terminal.fit_transform_output(X, groups_metadata=metadata)
    assert_false(terminal.estimator.transformer.__sklearn_is_fitted__())
    assert_false(terminal.estimator.estimator.__sklearn_is_fitted__())
    with assert_raises(contains="groups are required"):
        _ = terminal.fit(X, y, groups_metadata=no_metadata)

    _ = terminal.fit(X, y, groups_metadata=metadata)
    var terminal_fit_inference = terminal.transform(X)
    same(terminal_fit_inference, inference)
    var terminal_training = terminal.fit_transform(X, y.copy(), groups_metadata=metadata)
    same(terminal_training, training)
    var terminal_inference = terminal.transform(X)
    same(terminal_inference, inference)
    emit("terminal_fit_inference", terminal_fit_inference)
    emit("terminal_training", terminal_training)
    emit("terminal_inference", terminal_inference)

    var terminal_table = terminal.fit_transform_table(X, y.copy(), groups_metadata=metadata)
    var terminal_output = terminal.fit_transform_output(X, y.copy(), groups_metadata=metadata)
    var terminal_labeled = terminal.set_output(transform="table").fit_transform_output(
        X, y.copy(), groups_metadata=metadata,
    )
    same(terminal_table.values(), training)
    same(terminal_output[NDArray[DType.float64]], training)
    same(terminal_labeled[Table].values(), training)
    assert_equal(terminal_table.schema().names, ["lineardiscriminantanalysis0"])
    assert_equal(terminal_labeled[Table].schema().names, terminal_table.schema().names)
    same(terminal.transform(X), inference)
    emit("terminal_table", terminal_table.values())
    emit("terminal_selected_dense", terminal_output[NDArray[DType.float64]])
    emit("terminal_selected_table", terminal_labeled[Table].values())

    var terminal_in_prefix = Pipeline(terminal^, LDA(n_components=1))
    same(
        terminal_in_prefix.fit_transform(X, y.copy(), groups_metadata=metadata),
        expected_training,
    )
    same(terminal_in_prefix.transform(X), expected_inference)
    same(
        terminal_in_prefix.fit_transform_table(X, y.copy(), groups_metadata=metadata).values(),
        expected_training,
    )
    var prefixed_output = terminal_in_prefix.fit_transform_output(
        X, y.copy(), groups_metadata=metadata,
    )
    same(prefixed_output[NDArray[DType.float64]], expected_training)
    print("PASS: grouped TargetEncoder–LDA pipeline as final estimator and inside a prefix")
