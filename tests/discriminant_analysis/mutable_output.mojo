"""Route copy flags through frozen PLS before selecting LDA output."""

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
    with assert_raises(contains="TypeError: Pipeline.transform_output"):
        _ = pipe.estimator.transform_output(query, metadata={"pls_copy": False})
    var expected = pipe.transform(query)
    for copy in [True, False]:
        var metadata = {"scale_copy": True, "pls_copy": copy}
        _ = pipe.set_output(transform="default")
        var dense = pipe.transform_output(query, metadata=metadata)
        same(dense[Array], expected)
        _ = pipe.set_output(transform="table")
        var labeled = pipe.transform_output(query, metadata=metadata)
        same(labeled[Table].values(), expected)
        assert_equal(labeled[Table].schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(labeled[Table].schema().dtypes, ["float64"])
        same(query, before)
        ref values = labeled[Table].values()
        for row in range(values.shape[0]):
            print("mutable_prefix_output", String(dtype), Int(copy), values.item(row, 0))


def main() raises:
    check_projection[DType.float32]()
    check_projection[DType.float64]()
    print("PASS: mutable intermediate copy routing for LDA output")
