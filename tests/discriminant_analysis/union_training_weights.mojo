"""Weighted FeatureUnion training projections before dense LDA."""

from std.testing import assert_equal, assert_false, assert_raises

from moxie.compose import ColumnTable
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.frozen import FrozenEstimator
from moxie.pipeline import FeatureUnion, Pipeline, UnionPair, union_step
from moxie.preprocessing import StandardScaler

from composition import blobs, labels, same, score_weights


def check[dtype: DType]() raises:
    comptime Table = ColumnTable[dtype]
    comptime Scaler = StandardScaler[dtype]
    comptime LDA = LinearDiscriminantAnalysis[dtype]
    var X = blobs[dtype](45, 4)
    var before = X.copy()
    var y = labels(45)
    var left = Scaler()
    _ = left.set_fit_request(sample_weight="left_weight")
    var right = Scaler(with_std=False)
    _ = right.set_fit_request(sample_weight="right_weight")
    var frozen = Scaler(with_mean=False)
    _ = frozen.set_transform_request(copy="branch_copy").fit(blobs[dtype](45, 4, offset=45))
    var inner = FeatureUnion(UnionPair(
        union_step[dtype]("right", right^),
        union_step[dtype]("frozen", FrozenEstimator(frozen^)),
    ))
    var union = FeatureUnion(UnionPair(
        union_step[dtype]("left", left^),
        union_step[dtype]("inner", inner^),
    ))
    var pipe = Pipeline(union^, LDA(n_components=1))
    var metadata = {
        "left_weight": score_weights[dtype](45),
        "right_weight": score_weights[dtype](45, offset=3),
    }
    var requests = pipe.get_fit_weight_requests()
    assert_equal(len(requests), 2)
    assert_equal(requests[0].requested_name().value(), "left_weight")
    assert_equal(requests[1].requested_name().value(), "right_weight")
    var unknown = metadata.copy()
    unknown["unused"] = score_weights[dtype](45)
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = pipe.fit(X, y, metadata=unknown, copy_metadata={"branch_copy": False})
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = pipe.fit_transform_table(X, y.copy(), metadata=metadata, copy_metadata={"unused": False})
    assert_false(pipe.transformer.transformer_list.first.estimator.__sklearn_is_fitted__())
    assert_false(pipe.transformer.transformer_list.second.estimator.transformer_list.first.estimator.__sklearn_is_fitted__())
    assert_false(pipe.estimator.__sklearn_is_fitted__())

    var reference = pipe.fit_transform(X, y.copy(), metadata=metadata)
    for copy in [True, False]:
        var flags = {"branch_copy": copy}
        _ = pipe.fit(X, y, metadata=metadata, copy_metadata=flags)
        same(pipe.transform(X), reference)
        var dense = pipe.fit_transform(X, y.copy(), metadata=metadata, copy_metadata=flags)
        var table = pipe.fit_transform_table(X, y.copy(), metadata=metadata, copy_metadata=flags)
        var output = pipe.set_output(transform="table").fit_transform_output(
            X, y.copy(), metadata=metadata, copy_metadata=flags,
        )
        same(dense, reference)
        same(table.values(), reference)
        same(output[Table].values(), reference)
        assert_equal(table.schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(table.schema().dtypes, [String(dtype)])
        assert_equal(output[Table].schema().names, table.schema().names)
        same(X, before)
        for row in range(dense.shape[0]):
            print("union_weighted_projection", String(dtype), Int(copy), dense.item(row, 0))
    ref left_mean = pipe.transformer.transformer_list.first.estimator.mean_.value()
    ref right_mean = pipe.transformer.transformer_list.second.estimator.transformer_list.first.estimator.mean_.value()
    for col in range(left_mean.size):
        print("union_weighted_means", String(dtype), left_mean.item(col), right_mean.item(col))


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    print("PASS: FeatureUnion routes fit weights and copy flags into LDA training")
