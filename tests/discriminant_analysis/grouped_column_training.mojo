"""Grouped training on mixed native columns before LDA with string labels."""

from std.testing import assert_equal, assert_false, assert_raises
from numojo import NDArray, Shape, zeros

from moxie.utils._categorical import categorical_column
from moxie.base import clone
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.model_selection import GroupKFold, SplitLabels
from moxie.pipeline import Passthrough, Pipeline, make_pipeline
from moxie.preprocessing import StandardScaler, TargetEncoder

from composition import same


comptime Dense = NDArray[DType.float64]
comptime Table = ColumnTable[DType.float64]


def binary_target(y: List[String]) raises -> Dense:
    var result = zeros[DType.float64](Shape(len(y)))
    for row in range(len(y)):
        if y[row] != "no" and y[row] != "yes":
            raise Error("expected no or yes")
        result.unsafe_set(row, 1.0 if y[row] == "yes" else 0.0)
    return result^


def table(signal: List[Float64], categories: List[Optional[String]]) raises -> Table:
    var values = zeros[DType.float64](Shape(len(signal), 1))
    for row in range(len(signal)):
        values.unsafe_set(row, signal[row])
    var result = Table(values^, ["signal"])
    result.add_categorical("category", categorical_column(categories))
    return result^


def emit(name: String, projection: Dense) raises:
    assert_equal(projection.shape[1], 1)
    for row in range(projection.shape[0]):
        print(name, projection.item(row, 0))


def main() raises:
    var train = table(
        [1., 4., 2., 3., 9., 4., 2., 5., 3., 7., 4., 2., 6., 3., 9., 2., 4., 3.],
        ["a", "b", "c", "a", "b", "c", "a", "b", "c",
         "a", "b", "c", "a", "b", "c", "a", "b", "c"],
    )
    var query = table([3., 7., 2.], ["new", "b", "a"])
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

    var signal: List[String] = ["signal"]
    var category: List[String] = ["category"]
    var signal_scaler = StandardScaler()
    _ = signal_scaler.set_fit_request(sample_weight="signal_weight")
    var columns = ColumnTransformer(
        ColumnEntry("scaled", signal_scaler^, signal^),
        ColumnEntry("encoded", TargetEncoder(cv=GroupKFold(3), smooth=1.0), category^),
        n_jobs=2,
    )
    var pipe = make_pipeline(
        columns.copy().as_table_transformer(encode_target=binary_target),
        LinearDiscriminantAnalysis[DType.float64, String](n_components=1),
    )
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.fit(train, y, groups_metadata=unexpected)
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.fit_transform_output(train, y.copy(), groups_metadata=unexpected)
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.__sklearn_is_fitted__())

    var reference = clone(pipe.estimator)
    var cross_fitted = columns.fit_transform(train, binary_target(y), groups_metadata=metadata)
    var expected = reference.fit_transform(cross_fitted, y.copy())
    var expected_query = reference.transform(columns.transform(query))

    _ = pipe.fit(train, y, groups_metadata=metadata)
    same(pipe.transform(query), expected_query)
    assert_equal(pipe.estimator.classes_, ["no", "yes"])
    assert_equal(pipe.n_features_in_(), 2)
    assert_equal(pipe.transformer.get_feature_names_out(), ["scaled__signal", "encoded__category"])
    emit("fit_query", pipe.transform(query))
    var projected = pipe.fit_transform(train, y.copy(), groups_metadata=metadata)
    same(projected, expected)
    emit("training", projected)
    emit("train_inference", pipe.transform(train))
    emit("query", pipe.transform(query))

    var labeled = pipe.fit_transform_table(train, y.copy(), groups_metadata=metadata)
    assert_equal(labeled.schema().names, ["lineardiscriminantanalysis0"])
    assert_equal(labeled.schema().dtypes, ["float64"])
    same(labeled.values(), expected)
    emit("labeled", labeled.values())
    var selected = pipe.fit_transform_output(train, y.copy(), groups_metadata=metadata)
    same(selected[Dense], expected)
    emit("selected_dense", selected[Dense])
    _ = pipe.set_output(transform="table")
    selected = pipe.fit_transform_output(train, y.copy(), groups_metadata=metadata)
    assert_equal(selected[Table].schema().names, labeled.schema().names)
    same(selected[Table].values(), expected)
    emit("selected_table", selected[Table].values())
    same(pipe.transform_output(query)[Table].values(), expected_query)

    var fresh = clone(pipe)
    assert_false(fresh.transformer.__sklearn_is_fitted__())
    assert_false(fresh.estimator.__sklearn_is_fitted__())
    with assert_raises(contains="groups are required"):
        _ = fresh.fit(train, y, groups_metadata=Dict[String, SplitLabels]())
    assert_false(fresh.estimator.__sklearn_is_fitted__())
    var bad_labels = y.copy()
    bad_labels[0] = "bad"
    with assert_raises(contains="expected no or yes"):
        _ = pipe.fit(train, bad_labels, groups_metadata=metadata)
    same(pipe.transform(query), expected_query)
    var refitted = fresh.fit_transform_output(train, y.copy(), groups_metadata=metadata)
    same(refitted[Table].values(), expected)
    print("PASS: grouped mixed ColumnTable training before LDA")

    var weights = zeros[DType.float64](Shape(len(y)))
    var signal_weights = zeros[DType.float64](Shape(len(y)))
    for row in range(len(y)):
        weights.unsafe_set(row, Float64(1 + row % 7))
        signal_weights.unsafe_set(row, Float64(1 + row % 5))
    var weight_metadata = {"signal_weight": signal_weights.copy(), "training_weight": weights.copy()}
    var scaler = StandardScaler()
    _ = scaler.set_fit_request(sample_weight="training_weight")
    var weighted = Pipeline(
        clone(pipe.transformer), Pipeline(scaler.copy(), clone(pipe.estimator)),
    )
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = weighted.fit(train, y, groups_metadata=unexpected, metadata=weight_metadata)
    with assert_raises(contains="Pipeline.fit_transform got unexpected metadata keys"):
        _ = weighted.fit_transform(
            train, y.copy(), groups_metadata=metadata, metadata={"unused": weights.copy()},
        )
    with assert_raises(contains="supervised pipeline fit_transform requires y"):
        _ = weighted.fit_transform(train, groups_metadata=metadata, metadata=weight_metadata)
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = weighted.fit_transform_table(
            train, y.copy(), groups_metadata=unexpected, metadata=weight_metadata,
        )
    with assert_raises(contains="Pipeline.fit_transform_output got unexpected metadata keys"):
        _ = weighted.fit_transform_output(
            train, y.copy(), groups_metadata=metadata, metadata={"unused": weights.copy()},
        )
    with assert_raises(contains="supervised pipeline fit_transform_table requires y"):
        _ = weighted.fit_transform_table(train, groups_metadata=metadata, metadata=weight_metadata)
    with assert_raises(contains="supervised pipeline fit_transform_output requires y"):
        _ = weighted.fit_transform_output(train, groups_metadata=metadata, metadata=weight_metadata)
    assert_false(weighted.transformer.__sklearn_is_fitted__())
    assert_false(weighted.estimator.transformer.__sklearn_is_fitted__())
    assert_false(weighted.estimator.estimator.__sklearn_is_fitted__())

    var weighted_reference = clone(pipe.estimator)
    var weighted_columns = columns.fit_transform(
        train, binary_target(y), groups_metadata=metadata, metadata={"signal_weight": signal_weights.copy()},
    )
    var scaled = scaler.fit_transform(weighted_columns, sample_weight=weights)
    var expected_weighted = weighted_reference.fit_transform(scaled, y.copy())
    var expected_query_columns = columns.transform(query)
    var expected_weighted_query = weighted_reference.transform(scaler.transform(expected_query_columns))
    _ = weighted.fit(train, y, groups_metadata=metadata, metadata=weight_metadata)
    same(weighted.estimator.transformer.mean_.value(), scaler.mean_.value())
    same(weighted.transform(query), expected_weighted_query)
    emit("weighted_fit_query", weighted.transform(query))

    var weighted_projection = weighted.fit_transform(
        train, y.copy(), groups_metadata=metadata, metadata=weight_metadata,
    )
    same(weighted_projection, expected_weighted)
    ref trained_scaler = weighted.estimator.transformer
    same(trained_scaler.mean_.value(), scaler.mean_.value())
    emit("weighted_training", weighted_projection)
    for feature in range(trained_scaler.mean_.value().size):
        print("weighted_mean", trained_scaler.mean_.value().item(feature))

    var weighted_labeled = weighted.fit_transform_table(
        train, y.copy(), groups_metadata=metadata, metadata=weight_metadata,
    )
    assert_equal(weighted_labeled.schema().names, labeled.schema().names)
    assert_equal(weighted_labeled.schema().dtypes, labeled.schema().dtypes)
    same(weighted_labeled.values(), expected_weighted)
    same(weighted.transformer.transform(query), expected_query_columns)
    same(weighted.estimator.transformer.mean_.value(), scaler.mean_.value())
    emit("weighted_labeled", weighted_labeled.values())

    _ = weighted.set_output(transform="default")
    var weighted_selected = weighted.fit_transform_output(
        train, y.copy(), groups_metadata=metadata, metadata=weight_metadata,
    )
    same(weighted_selected[Dense], expected_weighted)
    same(weighted.transformer.transform(query), expected_query_columns)
    same(weighted.estimator.transformer.mean_.value(), scaler.mean_.value())
    emit("weighted_selected_dense", weighted_selected[Dense])

    # A final pipeline can itself consume both metadata dictionaries.
    var nested = Pipeline(Passthrough[Table](), clone(weighted))
    _ = nested.set_output(transform="table")
    var nested_labeled = nested.fit_transform_table(
        train, y.copy(), groups_metadata=metadata, metadata=weight_metadata,
    )
    assert_equal(nested_labeled.schema().names, labeled.schema().names)
    same(nested_labeled.values(), expected_weighted)
    same(nested.estimator.transformer.transform(query), expected_query_columns)
    same(nested.estimator.estimator.transformer.mean_.value(), scaler.mean_.value())
    weighted_selected = nested.fit_transform_output(
        train, y.copy(), groups_metadata=metadata, metadata=weight_metadata,
    )
    assert_equal(weighted_selected[Table].schema().names, labeled.schema().names)
    assert_equal(weighted_selected[Table].schema().dtypes, labeled.schema().dtypes)
    same(weighted_selected[Table].values(), expected_weighted)
    same(nested.estimator.transformer.transform(query), expected_query_columns)
    same(nested.estimator.estimator.transformer.mean_.value(), scaler.mean_.value())
    emit("weighted_selected_table", weighted_selected[Table].values())
    same(nested.transform_output(query)[Table].values(), expected_weighted_query)
    assert_equal(nested.estimator.estimator.estimator.classes_, ["no", "yes"])
    print("PASS: groups and aliased weights route jointly before LDA")
