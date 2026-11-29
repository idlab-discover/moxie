"""Fit-weight and copy routing together in LDA training projections."""

from numojo import NDArray
from std.testing import assert_equal, assert_false, assert_raises

from moxie.compose import ColumnTable
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.frozen import FrozenEstimator
from moxie.pipeline import Pipeline
from moxie.preprocessing import StandardScaler

from composition import blobs, labels, same, score_weights


def check_training[dtype: DType]() raises:
    comptime Array = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    comptime Scaler = StandardScaler[dtype]
    comptime Frozen = FrozenEstimator[Scaler]
    comptime LDA = LinearDiscriminantAnalysis[dtype]
    var X = blobs[dtype](45, 4)
    var prefit = blobs[dtype](45, 4, offset=45)
    var original = X.copy()
    var y = labels(45)
    var weights = score_weights[dtype](45)
    var fit_metadata = {"training_weight": weights.copy()}
    var center = Scaler(with_std=False)
    _ = center.fit(prefit)
    _ = center.set_transform_request(copy="center_copy")
    var scale = Scaler(with_mean=False)
    _ = scale.fit(prefit)
    _ = scale.set_transform_request(copy="scale_copy")
    var scaler = Scaler()
    _ = scaler.set_fit_request(sample_weight="training_weight")
    var pipe = Pipeline(
        Frozen(center.copy()),
        Pipeline(scaler.copy(), Pipeline(Frozen(scale.copy()), LDA(n_components=1))),
    )
    var weighted_input = scaler.fit_transform(center.transform(X), sample_weight=weights)
    var projected_input = scale.transform(weighted_input)
    var lda = LDA(n_components=1)
    var expected = lda.fit_transform(projected_input, y.copy())

    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = pipe.fit_transform_table(
            X, y.copy(), metadata=fit_metadata, copy_metadata={"unknown": False},
        )
    with assert_raises(contains="Pipeline.fit_transform_output got unexpected metadata keys"):
        _ = pipe.fit_transform_output(
            X, y.copy(), metadata={"unknown": weights.copy()}, copy_metadata={"center_copy": False, "scale_copy": True},
        )
    assert_false(pipe.estimator.estimator.estimator.__sklearn_is_fitted__())
    assert_false(pipe.estimator.transformer.__sklearn_is_fitted__())

    for copy in [False, True]:
        var copy_metadata = {"center_copy": copy, "scale_copy": not copy}
        var table = pipe.fit_transform_table(X, y.copy(), metadata=fit_metadata, copy_metadata=copy_metadata)
        same(table.values(), expected)
        assert_equal(table.schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(table.schema().dtypes, [String(dtype)])

        _ = pipe.set_output(transform="default")
        var dense = pipe.fit_transform_output(X, y.copy(), metadata=fit_metadata, copy_metadata=copy_metadata)
        same(dense[Array], expected)

        _ = pipe.set_output(transform="table")
        var selected = pipe.fit_transform_output(X, y.copy(), metadata=fit_metadata, copy_metadata=copy_metadata)
        same(selected[Table].values(), expected)
        assert_equal(selected[Table].schema().names, table.schema().names)
        assert_equal(selected[Table].schema().dtypes, table.schema().dtypes)

        ref mean = pipe.estimator.transformer.mean_.value()
        same(mean, scaler.mean_.value())
        same(X, original)
        for col in range(mean.size):
            print("mean", String(dtype), Int(copy), mean.item(col))
        for row in range(X.shape[0]):
            print("projection", String(dtype), Int(copy),
                  table.values().item(row, 0), dense[Array].item(row, 0),
                  selected[Table].values().item(row, 0))

    var empty_copy = Dict[String, Bool]()
    same(pipe.fit_transform_table(X, y.copy(), metadata=fit_metadata, copy_metadata=empty_copy).values(), expected)
    same(pipe.fit_transform_output(X, y.copy(), metadata=fit_metadata, copy_metadata=empty_copy)[Table].values(), expected)

    var empty_weights = Dict[String, Array]()
    var copy_only = {"center_copy": False, "scale_copy": True}
    var unweighted = pipe.fit_transform(X, y.copy(), metadata=copy_only)
    same(pipe.fit_transform_table(X, y.copy(), metadata=empty_weights, copy_metadata=copy_only).values(), unweighted)
    same(pipe.fit_transform_output(X, y.copy(), metadata=empty_weights, copy_metadata=copy_only)[Table].values(), unweighted)
    same(X, original)


def check_pipeline_prefix[dtype: DType]() raises:
    comptime Table = ColumnTable[dtype]
    comptime Scaler = StandardScaler[dtype]
    comptime Frozen = FrozenEstimator[Scaler]
    comptime LDA = LinearDiscriminantAnalysis[dtype]
    var X = blobs[dtype](45, 4)
    var original = X.copy()
    var y = labels(45)
    var weights = score_weights[dtype](45)
    var prefit = blobs[dtype](45, 4, offset=45)
    var center = Scaler(with_std=False)
    _ = center.fit(prefit)
    _ = center.set_transform_request(copy="prefix_copy")
    var scaler = Scaler()
    _ = scaler.set_fit_request(sample_weight="prefix_weight")
    var prefix = Pipeline(Frozen(center.copy()), Pipeline(scaler.copy(), LDA(n_components=2)))
    var pipe = Pipeline(prefix^, LDA(n_components=1))
    var metadata = {"prefix_weight": weights.copy()}
    var flags = {"prefix_copy": False}

    with assert_raises(contains="Pipeline.fit_transform got unexpected metadata keys"):
        _ = pipe.fit_transform(X, y.copy(), metadata={"unknown": weights.copy()})
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = pipe.fit_transform_table(X, y.copy(), metadata=metadata, copy_metadata={"unknown": False})
    assert_false(pipe.transformer.estimator.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.__sklearn_is_fitted__())

    var intermediate = scaler.fit_transform(center.transform(X), sample_weight=weights)
    var first = LDA(n_components=2)
    var last = LDA(n_components=1)
    var expected = last.fit_transform(first.fit_transform(intermediate, y.copy()), y.copy())

    _ = pipe.fit(X, y, metadata=metadata, copy_metadata=flags)
    var fitted = pipe.transform(X)
    var weighted = pipe.fit_transform(X, y.copy(), metadata=metadata)
    var dense = pipe.fit_transform(X, y.copy(), metadata=metadata, copy_metadata=flags)
    var table = pipe.fit_transform_table(X, y.copy(), metadata=metadata, copy_metadata=flags)
    var selected = pipe.set_output(transform="table").fit_transform_output(
        X, y.copy(), metadata=metadata, copy_metadata=flags,
    )
    same(fitted, expected)
    same(weighted, expected)
    same(dense, expected)
    same(table.values(), expected)
    same(selected[Table].values(), expected)
    assert_equal(table.schema().names, ["lineardiscriminantanalysis0"])
    assert_equal(selected[Table].schema().names, table.schema().names)
    same(X, original)
    ref mean = pipe.transformer.estimator.transformer.mean_.value()
    same(mean, scaler.mean_.value())
    for col in range(mean.size):
        print("prefix_mean", String(dtype), mean.item(col))
    for row in range(X.shape[0]):
        print("prefix_projection", String(dtype), fitted.item(row, 0), weighted.item(row, 0),
              dense.item(row, 0), table.values().item(row, 0), selected[Table].values().item(row, 0))


def main() raises:
    check_training[DType.float32]()
    check_training[DType.float64]()
    print("PASS: joint fit-weight and copy routing for LDA training projections")
    check_pipeline_prefix[DType.float32]()
    check_pipeline_prefix[DType.float64]()
    print("PASS: supervised LDA prefixes route training weights and copy flags")
