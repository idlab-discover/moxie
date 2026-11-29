"""Check borrowed and mutable queries through frozen PLS and LDA."""

from numojo import NDArray, Shape, zeros
from std.testing import assert_equal, assert_raises
from moxie.compose import ColumnTable
from moxie.cross_decomposition import PLSRegression
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.frozen import FrozenEstimator
from moxie.pipeline import Pipeline
from moxie.preprocessing import StandardScaler

from composition import blobs, labels, same


def check_projection[dtype: DType]() raises:
    # PLS projects to Float64 for either query dtype.
    comptime Array = NDArray[DType.float64]
    comptime Table = ColumnTable[DType.float64]
    var x = blobs[dtype](45, 4)
    var query = blobs[dtype](7, 4, offset=45)
    var before = query.copy()
    var target = zeros[dtype](Shape(45))
    for row in range(45):
        target.unsafe_set(row, x.item(row, 0))
    var pls = PLSRegression[dtype](1, scale=False)
    _ = pls.set_transform_request(copy=String("pls_copy"))
    _ = pls.fit(x, target)
    var scaler = StandardScaler[dtype]()
    _ = scaler.set_transform_request(copy=String("scale_copy"))
    var scaled = scaler.fit_transform(x)
    var projected = pls.transform(scaled)
    var lda = LinearDiscriminantAnalysis[DType.float64](n_components=1)
    _ = lda.fit(projected, labels(45))
    var tail = Pipeline(FrozenEstimator(pls^), lda^)
    var pipe = Pipeline(scaler^, tail^)
    var wrong_width = blobs[dtype](7, 3, offset=45)
    with assert_raises(contains="TypeError: Pipeline.transform_output"):
        _ = pipe.transform_output(wrong_width, metadata={"pls_copy": False, "unknown": True})
    with assert_raises(contains="TypeError: Pipeline.transform_table"):
        _ = pipe.transform_table(
            wrong_width, metadata={"pls_copy": False, "unknown": True}
        )
    var expected = pipe.transform(query)
    var expected_first = pipe.estimator.transform(query)
    same(pipe.transform_table(query, metadata=Dict[String, Bool]()).values(), expected)
    var inplace_query = before.copy()
    var empty = Dict[String, Bool]()
    var table_without_metadata = pipe.estimator.transform_table_inplace(
        inplace_query, metadata=empty,
    )
    same(table_without_metadata.values(), expected_first)
    same(inplace_query, before)
    var output_without_metadata = pipe.estimator.transform_output_inplace(
        inplace_query, metadata=empty,
    )
    same(output_without_metadata[Array], expected_first)
    same(inplace_query, before)
    var invalid = {"pls_copy": False, "unknown": True}
    with assert_raises(contains="TypeError: Pipeline.transform_table_inplace"):
        _ = pipe.estimator.transform_table_inplace(inplace_query, metadata=invalid)
    same(inplace_query, before)
    with assert_raises(contains="TypeError: Pipeline.transform_output_inplace"):
        _ = pipe.estimator.transform_output_inplace(inplace_query, metadata=invalid)
    same(inplace_query, before)
    for copy in [True, False]:
        var metadata = {"scale_copy": True, "pls_copy": copy}
        _ = pipe.set_output(transform="default")
        var dense = pipe.transform_output(query, metadata=metadata)
        same(dense[Array], expected)
        var table = pipe.transform_table(query, metadata=metadata)
        same(table.values(), expected)
        var first_metadata = {"pls_copy": copy}
        var first_dense = pipe.estimator.transform_output(query, metadata=first_metadata)
        same(first_dense[Array], expected_first)
        var first_table = pipe.estimator.transform_table(query, metadata=first_metadata)
        same(first_table.values(), expected_first)
        var expected_query = before.copy()
        _ = pipe.estimator.transformer.transform(expected_query, copy=copy)
        inplace_query = before.copy()
        var inplace_table = pipe.estimator.transform_table_inplace(
            inplace_query, metadata=first_metadata,
        )
        same(inplace_table.values(), expected_first)
        same(inplace_query, expected_query)
        assert_equal(inplace_table.schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(inplace_table.schema().dtypes, ["float64"])
        inplace_query = before.copy()
        var inplace_dense = pipe.estimator.transform_output_inplace(
            inplace_query, metadata=first_metadata,
        )
        same(inplace_dense[Array], expected_first)
        same(inplace_query, expected_query)
        assert_equal(table.schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(table.schema().dtypes, ["float64"])
        same(query, before)
        _ = pipe.set_output(transform="table")
        var labeled = pipe.transform_output(query, metadata=metadata)
        same(labeled[Table].values(), expected)
        var first_labeled = pipe.estimator.transform_output(query, metadata=first_metadata)
        same(first_labeled[Table].values(), expected_first)
        inplace_query = before.copy()
        var inplace_output = pipe.estimator.transform_output_inplace(
            inplace_query, metadata=first_metadata,
        )
        same(inplace_output[Table].values(), expected_first)
        same(inplace_query, expected_query)
        assert_equal(inplace_output[Table].schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(inplace_output[Table].schema().dtypes, ["float64"])
        assert_equal(first_labeled[Table].schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(labeled[Table].schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(labeled[Table].schema().dtypes, ["float64"])
        same(query, before)
        ref values = labeled[Table].values()
        ref table_values = table.values()
        ref first_output_values = first_labeled[Table].values()
        ref first_table_values = first_table.values()
        ref inplace_output_values = inplace_output[Table].values()
        ref inplace_table_values = inplace_table.values()
        for row in range(values.shape[0]):
            print("mutable_prefix_output", String(dtype), Int(copy), values.item(row, 0))
            print("mutable_prefix_table", String(dtype), Int(copy), table_values.item(row, 0))
            print("first_mutable_prefix_output", String(dtype), Int(copy), first_output_values.item(row, 0))
            print("first_mutable_prefix_table", String(dtype), Int(copy), first_table_values.item(row, 0))
            print("first_inplace_output", String(dtype), Int(copy), inplace_output_values.item(row, 0))
            print("first_inplace_table", String(dtype), Int(copy), inplace_table_values.item(row, 0))
            for column in range(inplace_query.shape[1]):
                print("first_inplace_query", String(dtype), Int(copy), inplace_query.item(row, column))


def main() raises:
    check_projection[DType.float32]()
    check_projection[DType.float64]()
    print("PASS: borrowed and in-place copy routing for LDA output and table")
