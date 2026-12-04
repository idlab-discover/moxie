"""Copy and fit-weight routing through a ColumnTransformer prefix before LDA."""

from std.testing import assert_equal, assert_false, assert_raises
from numojo import NDArray
from moxie.pipeline._composition import _ProjectionCopyRoutingPipeline
from moxie.metadata_routing import FitTransformWeightRouter
from moxie.base import TransformerMixin, clone
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.pipeline import Pipeline
from moxie.preprocessing import StandardScaler

from composition import blobs, labels, same, score_weights


comptime Array = NDArray[DType.float64]
comptime Table = ColumnTable[DType.float64]


def check_projection[P: _ProjectionCopyRoutingPipeline & Deinitable, //](
    var prefix: P, var query: P.Input, expected: Array, var lda: LinearDiscriminantAnalysis[],
    kind: String,
) raises where P.Transformed == Array and conforms_to(P.Input, Copyable) and conforms_to(P.Input, Deinitable):
    var before = query.copy()
    var pipe = Pipeline(prefix^, lda^)
    var invalid = {"scale_copy": False, "unknown": True}
    with assert_raises(contains="TypeError: Pipeline.transform_output_inplace"):
        _ = pipe.transform_output_inplace(query, metadata=invalid)

    for copy in [True, False]:
        var metadata = {"scale_copy": copy}
        same(pipe.transform(query, metadata=metadata), expected)
        var table = pipe.transform_table(query, metadata=metadata)
        same(table.values(), expected)
        var inplace_table = pipe.transform_table_inplace(query, metadata=metadata)
        same(inplace_table.values(), expected)
        assert_equal(table.schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(inplace_table.schema().names, table.schema().names)
        assert_equal(inplace_table.schema().dtypes, ["float64"])
        _ = pipe.set_output(transform="default")
        same(pipe.transform_output(query, metadata=metadata)[Array], expected)
        same(pipe.transform_output_inplace(query, metadata=metadata)[Array], expected)
        _ = pipe.set_output(transform="table")
        var output = pipe.transform_output(query, metadata=metadata)
        var inplace_output = pipe.transform_output_inplace(query, metadata=metadata)
        same(output[Table].values(), expected)
        same(inplace_output[Table].values(), expected)
        assert_equal(output[Table].schema().names, table.schema().names)
        assert_equal(inplace_output[Table].schema().names, table.schema().names)
        comptime if P.Input == Table:
            ref actual = rebind[Table](query)
            ref original = rebind[Table](before)
            same(actual.values(), original.values())
            assert_equal(actual.schema().names, original.schema().names)
        else:
            same(rebind[Array](query), rebind[Array](before))
        ref values = inplace_output[Table].values()
        for row in range(values.shape[0]):
            print("column_lda_projection", kind, Int(copy), values.item(row, 0))


def check_weighted_training[P: FitTransformWeightRouter & TransformerMixin & Copyable & Deinitable, //](
    var prefix: P, train: P.Input, query: P.Input, kind: String,
) raises where P.Transformed == Array and P.FitMetadataWeight == Array:
    var scaler = StandardScaler()
    _ = scaler.set_fit_request(sample_weight="next_weight")
    comptime Pipe = Pipeline[P, Pipeline[StandardScaler[], LinearDiscriminantAnalysis[]]]
    var pipe = Pipe(prefix^, Pipeline(scaler^, LinearDiscriminantAnalysis[](n_components=1)))
    var y = labels(45)
    var column_weights = score_weights[DType.float64](45)
    var next_weights = score_weights[DType.float64](45, offset=3)
    var metadata = {"column_weight": column_weights.copy(), "next_weight": next_weights.copy()}

    var requests = pipe.get_fit_weight_requests()
    assert_equal(len(requests), 2)
    assert_equal(requests[0].requested_name().value(), "column_weight")
    assert_equal(requests[1].requested_name().value(), "next_weight")
    var invalid = metadata.copy()
    invalid["unknown"] = column_weights.copy()
    ref routed = rebind[Dict[String, Pipe.FitMetadataWeight]](metadata)
    ref rejected = rebind[Dict[String, Pipe.FitMetadataWeight]](invalid)
    with assert_raises(contains="TypeError: Pipeline.fit got unexpected metadata keys"):
        _ = pipe.fit(train, y, metadata=rejected)
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.transformer.__sklearn_is_fitted__())

    var plain = clone(pipe)
    _ = plain.fit(train, y, metadata=routed)
    var expected = plain.transform(train)
    same(pipe.fit_transform(train, y.copy(), metadata=routed), expected)
    var table = pipe.fit_transform_table(train, y.copy(), metadata=routed)
    same(table.values(), expected)
    assert_equal(table.schema().names, ["lineardiscriminantanalysis0"])
    _ = pipe.set_output(transform="table")
    var training = pipe.fit_transform_output(train, y.copy(), metadata=routed)
    same(training[Table].values(), expected)
    var column_output = rebind_var[Array](pipe.transformer.transform(train))
    for row in range(column_output.shape[0]):
        print("column_lda_weighted_prefix", kind, column_output.item(row, 0), column_output.item(row, 1))
    ref next_mean = pipe.estimator.transformer.mean_.value()
    for i in range(next_mean.size):
        print("column_lda_weighted_mean", kind, next_mean.item(i))
    var projected = pipe.transform(query)
    same(projected, plain.transform(query))
    for row in range(expected.shape[0]):
        print("column_lda_weighted", kind, "train", expected.item(row, 0))
    for row in range(projected.shape[0]):
        print("column_lda_weighted", kind, "query", projected.item(row, 0))


def main() raises:
    var x = blobs[DType.float64](45, 4)
    var query = blobs[DType.float64](7, 4, offset=45)
    var scaler = StandardScaler()
    _ = scaler.set_transform_request(copy="scale_copy")
    var columns = ColumnTransformer(
        ColumnEntry("scaled", scaler^, [0, 1]),
        ColumnEntry("raw", "passthrough", [1, 2, 3]),
        n_jobs=2,
    )
    var lda = LinearDiscriminantAnalysis[](n_components=1)
    var unset = Pipeline(columns.copy(), lda.copy())
    var weights = score_weights[DType.float64](45)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset.fit(x, labels(45), metadata={"sample_weight": weights^})
    assert_false(unset.transformer.__sklearn_is_fitted__())
    assert_false(unset.estimator.__sklearn_is_fitted__())

    _ = lda.fit(columns.fit_transform(x), labels(45))
    var expected = lda.transform(columns.transform(query))
    var table_columns = columns.copy().as_table_transformer()
    var table = Table(query.copy(), ["a", "b", "c", "d"])
    check_projection(columns^, query^, expected, lda.copy(), "array")
    check_projection(table_columns^, table^, expected, lda^, "table")
    print("PASS: borrowed and in-place copy routing through ColumnTransformer into LDA")

    var weighted = StandardScaler()
    _ = weighted.set_fit_request(sample_weight="column_weight")
    var weighted_cols = ColumnTransformer(
        ColumnEntry("scaled", weighted^, [0, 1]),
        ColumnEntry("raw", "passthrough", [1, 2, 3]),
        n_jobs=2,
    )
    var weighted_query = blobs[DType.float64](7, 4, offset=45)
    var named_train = Table(x.copy(), ["a", "b", "c", "d"])
    var named_query = Table(weighted_query.copy(), ["a", "b", "c", "d"])
    check_weighted_training(weighted_cols.copy(), x, weighted_query, "array")
    check_weighted_training(weighted_cols^.as_table_transformer(), named_train, named_query, "table")
    print("PASS: fit-weight routing through ColumnTransformer into nested LDA training projections")
