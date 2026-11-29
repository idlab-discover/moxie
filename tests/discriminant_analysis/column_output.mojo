"""Copy routing from a ColumnTransformer prefix into an LDA projection."""

from std.testing import assert_equal, assert_raises
from numojo import NDArray
from moxie._pipeline import _ProjectionCopyRoutingPipeline
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.pipeline import Pipeline
from moxie.preprocessing import StandardScaler

from composition import blobs, labels, same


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
    _ = lda.fit(columns.fit_transform(x), labels(45))
    var expected = lda.transform(columns.transform(query))
    var table_columns = columns.copy().as_table_transformer()
    var table = Table(query.copy(), ["a", "b", "c", "d"])
    check_projection(columns^, query^, expected, lda.copy(), "array")
    check_projection(table_columns^, table^, expected, lda^, "table")
    print("PASS: borrowed and in-place copy routing through ColumnTransformer into LDA")
