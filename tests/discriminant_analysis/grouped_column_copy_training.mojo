"""Joint group, weight and copy routing through mixed columns before LDA."""

from numojo import Shape, zeros
from std.testing import assert_equal, assert_false, assert_raises

from moxie.compose import ColumnEntry, ColumnTransformer
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.frozen import FrozenEstimator
from moxie.model_selection import GroupKFold, SplitLabels
from moxie.pipeline import Pipeline, make_pipeline
from moxie.preprocessing import StandardScaler, TargetEncoder

from composition import same
from grouped_column_training import Dense, Table, binary_target, emit, table


def check_copy(
    train: Table, query: Table, y: List[String],
    groups: Dict[String, SplitLabels], weights: Dict[String, Dense],
) raises:
    var prefit = zeros[DType.float64](Shape(3, 1))
    prefit.unsafe_set(0, 2.0)
    prefit.unsafe_set(1, 8.0)
    prefit.unsafe_set(2, 5.0)
    var center = StandardScaler(with_std=False)
    _ = center.fit(prefit)
    _ = center.set_transform_request(copy="column_copy")
    var column_scaler = StandardScaler(with_mean=False)
    _ = column_scaler.set_fit_request(sample_weight="signal_weight")
    var signal: List[String] = ["signal"]
    var category: List[String] = ["category"]
    var numeric = make_pipeline(FrozenEstimator(center.copy()), column_scaler^)
    var columns = ColumnTransformer(
        ColumnEntry("scaled", numeric^, signal^),
        ColumnEntry("encoded", TargetEncoder(cv=GroupKFold(3), smooth=1.0), category^),
    )
    var scaler = StandardScaler()
    _ = scaler.set_fit_request(sample_weight="training_weight")
    var scale = StandardScaler(with_mean=False)
    var prefit_dense = zeros[DType.float64](Shape(3, 2))
    for row in range(3):
        prefit_dense.unsafe_set(row * 2, prefit.item(row, 0))
        prefit_dense.unsafe_set(row * 2 + 1, Float64(row))
    _ = scale.fit(prefit_dense)
    var lda = LinearDiscriminantAnalysis[DType.float64, String](n_components=1)
    var unset = Pipeline(
        columns.copy().as_table_transformer(encode_target=binary_target),
        Pipeline(scaler.copy(), Pipeline(FrozenEstimator(scale.copy()), lda.copy())),
    )
    with assert_raises(contains="UnsetMetadataPassedError: copy"):
        _ = unset.fit(train, y, groups_metadata=groups, metadata=weights, copy_metadata={"copy": False})
    assert_false(unset.transformer.__sklearn_is_fitted__())
    assert_false(unset.estimator.transformer.__sklearn_is_fitted__())

    _ = scale.set_transform_request(copy="prefix_copy")
    var pipe = Pipeline(
        columns.copy().as_table_transformer(encode_target=binary_target),
        Pipeline(scaler.copy(), Pipeline(FrozenEstimator(scale.copy()), lda.copy())),
    )
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = pipe.fit(
            train, y, groups_metadata=groups, metadata=weights,
            copy_metadata={"column_copy": False, "prefix_copy": True, "unknown": False},
        )
    with assert_raises(contains="Pipeline.fit_transform got unexpected metadata keys"):
        _ = pipe.fit_transform(
            train, y.copy(), groups_metadata=groups, metadata=weights, copy_metadata={"unknown": True},
        )
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.estimator.estimator.__sklearn_is_fitted__())

    var original = train._select_numeric([0], False).copy()
    var cross_fitted = columns.fit_transform(
        train, binary_target(y), groups_metadata=groups,
        metadata={"signal_weight": weights["signal_weight"].copy()},
        copy_metadata={"column_copy": False},
    )
    var scaled = scaler.fit_transform(cross_fitted, sample_weight=weights["training_weight"])
    var expected = lda.fit_transform(scale.transform(scaled), y.copy())
    var expected_query = lda.transform(scale.transform(scaler.transform(columns.transform(query))))

    _ = pipe.fit(
        train, y, groups_metadata=groups, metadata=weights,
        copy_metadata={"column_copy": False, "prefix_copy": True},
    )
    same(pipe.transform(query), expected_query)
    emit("copy_fit_query", pipe.transform(query))
    var training = pipe.fit_transform(
        train, y.copy(), groups_metadata=groups, metadata=weights,
        copy_metadata={"column_copy": True, "prefix_copy": False},
    )
    same(training, expected)
    emit("copy_training", training)
    same(pipe.estimator.transformer.mean_.value(), scaler.mean_.value())
    same(pipe.transform(query), expected_query)
    assert_equal(pipe.estimator.estimator.estimator.classes_, ["no", "yes"])
    same(train._select_numeric([0], False), original)
    print("PASS: groups, aliased weights and copy flags route jointly before LDA")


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
    var weights = zeros[DType.float64](Shape(len(y)))
    var signal_weights = zeros[DType.float64](Shape(len(y)))
    for row in range(len(y)):
        weights.unsafe_set(row, Float64(1 + row % 7))
        signal_weights.unsafe_set(row, Float64(1 + row % 5))
    var weight_metadata = {"signal_weight": signal_weights.copy(), "training_weight": weights.copy()}
    check_copy(train, query, y, metadata, weight_metadata)
