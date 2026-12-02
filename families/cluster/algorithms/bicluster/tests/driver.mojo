"""Drive the public dense spectral bicluster estimators and their contracts."""

from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from numojo import NDArray, Shape, Strides, ones, zeros
from moxie import clone
from moxie.utils._random import RandomState
from moxie.cluster import (
    Biclusterer, BiclusterCount, SpectralBiclustering, SpectralBiclusteringParams,
    SpectralCoclustering, SpectralCoclusteringParams,
)
from moxie.cluster._kmeans import KMeansInit


def _fit_model[C: Biclusterer](mut model: C, x: C.Input, y: Optional[C.Target]) raises:
    _ = model.fit(x, y)


def _contracts[dtype: DType]() raises:
    var model = SpectralCoclustering[dtype]()
    var defaults: SpectralCoclusteringParams = model.get_params()
    assert_equal(defaults.n_clusters, 3)
    assert_equal(defaults.svd_method, "randomized")
    assert_equal(defaults.init.method, "k-means++")
    assert_equal(defaults.n_init, 10)
    assert_false(Bool(defaults.n_svd_vecs))
    assert_false(Bool(defaults.random_state))
    assert_false(defaults.mini_batch)
    assert_false(model.__sklearn_is_fitted__())

    var x = ones[dtype](Shape(8, 6))
    for r in range(8):
        for c in range(6):
            if r // 4 == c // 3:
                x.unsafe_set(r * 6 + c, Scalar[dtype](5 + r + c))
    with assert_raises():
        _ = model.biclusters_()
    with assert_raises():
        _ = model.get_shape(0)
    with assert_raises():
        _ = model.get_submatrix(0, x)

    _ = model.set_params(n_clusters=2, random_state=Optional[Int](7))
    _fit_model(model, x, Optional(zeros[dtype](Shape(1))))
    assert_true(model.__sklearn_is_fitted__())
    assert_equal(model.n_features_in_, 6)
    assert_equal(model.rows_.shape, Shape(2, 8))
    assert_equal(model.columns_.shape, Shape(2, 6))
    assert_equal(model.get_shape(-1), model.get_shape(1))
    with assert_raises():
        _ = model.get_indices(2)
    with assert_raises():
        _ = model.get_indices(-3)
    with assert_raises():
        _ = model.get_submatrix(0, ones[dtype](Shape(1, 1)))

    var masks = model.biclusters_()
    var indices = model.get_indices(0)
    var row = Int(indices[0].unsafe_get(0))
    var col = Int(indices[1].unsafe_get(0))
    assert_true(Bool(masks[0].unsafe_get(row)))
    assert_true(Bool(masks[1].unsafe_get(col)))
    model.rows_.unsafe_set(row, False)
    assert_true(Bool(masks[0].unsafe_get(row)))
    model.rows_.unsafe_set(row, True)
    var sub = model.get_submatrix(0, x)
    assert_equal(sub.unsafe_get(0), x.unsafe_get(row * 6 + col))
    sub.unsafe_set(0, 0)
    assert_true(x.unsafe_get(row * 6 + col) > 0)

    var cloned = clone(model)
    assert_false(cloned.__sklearn_is_fitted__())
    var configuration = cloned.get_params()
    assert_equal(configuration.n_clusters, 2)
    assert_equal(configuration.random_state.value(), 7)
    _ = cloned.set_params(configuration).fit(x)
    for i in range(8):
        assert_equal(model.row_labels_.unsafe_get(i), cloned.row_labels_.unsafe_get(i))

    var first = RandomState(26)
    var second = RandomState(26)
    _ = model.fit(x, random_state=first)
    _ = cloned.fit(x, random_state=second)
    assert_equal(first.next_uint32(), second.next_uint32())
    for i in range(6):
        assert_equal(model.column_labels_.unsafe_get(i), cloned.column_labels_.unsafe_get(i))

    var old = model.row_labels_.copy()
    with assert_raises():
        _ = model.fit(zeros[dtype](Shape(4, 6)))
    with assert_raises():
        _ = model.fit(zeros[dtype](Shape(4)))
    with assert_raises():
        _ = model.set_params(svd_method="arpack", n_svd_vecs=Optional[Int](2)).fit(x)
    for i in range(8):
        assert_equal(old.unsafe_get(i), model.row_labels_.unsafe_get(i))
    _ = model.set_params(svd_method="randomized", n_svd_vecs=Optional[Int]()).fit(x.T())
    assert_equal(model.n_features_in_, 8)
    assert_equal(model.rows_.shape, Shape(2, 6))
    assert_equal(model.columns_.shape, Shape(2, 8))
    var disconnected = zeros[dtype](Shape(9, 9))
    for r in range(9):
        for c in range(9):
            if r // 3 == c // 3:
                disconnected.unsafe_set(r * 9 + c, Scalar[dtype](2 + r + c))
    _ = model.set_params(n_clusters=3, svd_method="arpack").fit(disconnected)
    for r in range(9):
        var label = Int(model.row_labels_.unsafe_get(r))
        assert_true(Bool(model.rows_.unsafe_get(label * 9 + r)))
    print("PASS: co-clustering contracts", dtype)


def _checkerboard_contracts[dtype: DType]() raises:
    var model = SpectralBiclustering[dtype]()
    var defaults: SpectralBiclusteringParams = model.get_params()
    assert_equal(defaults.n_clusters[Int], 3)
    assert_equal(defaults.method, "bistochastic")
    assert_equal(defaults.n_components, 6)
    assert_equal(defaults.n_best, 3)
    assert_equal(defaults.svd_method, "randomized")
    assert_equal(defaults.init.method, "k-means++")
    assert_equal(defaults.n_init, 10)
    assert_false(Bool(defaults.n_svd_vecs))
    assert_false(Bool(defaults.random_state))
    assert_false(defaults.mini_batch)
    assert_false(model.__sklearn_is_fitted__())

    var x = zeros[dtype](Shape(9, 8))
    for r in range(9):
        for c in range(8):
            x.unsafe_set(r * 8 + c, Scalar[dtype](2 + (r // 3 + 1) * (c // 4 + 1)))
    with assert_raises():
        _ = model.biclusters_()
    with assert_raises():
        _ = model.get_indices(0)
    with assert_raises():
        _ = model.get_submatrix(0, x)

    model = SpectralBiclustering[dtype](n_clusters=(3, 2), method="log", random_state=7)
    _fit_model(model, x, Optional(zeros[dtype](Shape(1))))
    assert_true(model.__sklearn_is_fitted__())
    assert_equal(model.n_features_in_, 8)
    assert_equal(model.rows_.shape, Shape(6, 9))
    assert_equal(model.columns_.shape, Shape(6, 8))
    assert_equal(model.get_shape(-1), model.get_shape(5))
    var masks = model.biclusters_()
    for i in range(6):
        for r in range(9):
            assert_equal(Bool(masks[0].unsafe_get(i * 9 + r)), Int(model.row_labels_.unsafe_get(r)) == i // 2)
        for c in range(8):
            assert_equal(Bool(masks[1].unsafe_get(i * 8 + c)), Int(model.column_labels_.unsafe_get(c)) == i % 2)
    with assert_raises():
        _ = model.get_indices(6)
    with assert_raises():
        _ = model.get_indices(-7)

    var cloned = clone(model)
    assert_false(cloned.__sklearn_is_fitted__())
    var configuration = cloned.get_params()
    assert_equal(configuration.n_clusters[Tuple[Int, Int]], (3, 2))
    assert_equal(configuration.random_state.value(), 7)
    _ = cloned.set_params(configuration).fit(x)
    for i in range(9):
        assert_equal(cloned.row_labels_.unsafe_get(i), model.row_labels_.unsafe_get(i))

    var first = RandomState(26)
    var second = RandomState(26)
    _ = model.fit(x, random_state=first)
    _ = cloned.fit(x, random_state=second)
    assert_equal(first.next_uint32(), second.next_uint32())
    for i in range(8):
        assert_equal(cloned.column_labels_.unsafe_get(i), model.column_labels_.unsafe_get(i))

    with assert_raises():
        _ = model.fit(zeros[dtype](Shape(4)))
    with assert_raises():
        _ = model.set_params(n_best=7).fit(x)
    assert_equal(model.n_features_in_, 8)
    assert_equal(model.rows_.shape, Shape(6, 9))
    _ = model.set_params(
        n_best=2, n_clusters=BiclusterCount((2, 3)), random_state=Optional[Int](),
    ).fit(x.T())
    assert_false(Bool(model.get_params().random_state))
    assert_equal(model.n_features_in_, 9)
    assert_equal(model.rows_.shape, Shape(6, 8))
    assert_equal(model.columns_.shape, Shape(6, 9))
    print("PASS: biclustering contracts", dtype)


def _print_fit[dtype: DType]() raises:
    var args = argv()
    var rows = Int(args[3])
    var cols = Int(args[4])
    var ncv = Int(args[7])
    var backing = zeros[dtype](Shape(rows, cols * 2))
    var x = backing.view_with_layout(Shape(rows, cols), Strides(cols * 2, -2), 2 * cols - 1)
    var raw = open(args[2], "r").read()
    var data = raw.split("\n")
    for r in range(rows):
        for c in range(cols):
            x.unsafe_set(r * cols * 2 - c * 2, Float64(data[r * cols + c]).cast[dtype]())
    var init = KMeansInit[DType.float64](String(args[9]))
    if args[9] == "array":
        var initial = zeros[DType.float64](Shape(Int(args[5]), Int(args[11])))
        for i in range(initial.size):
            initial.unsafe_set(i, Float64(data[rows * cols + i]))
        init = KMeansInit[DType.float64](initial)
    if len(args) > 12:
        var counts = BiclusterCount((Int(args[5]), Int(args[13])))
        if args[14] == "square":
            counts = BiclusterCount(Int(args[5]))
        var biclustering = SpectralBiclustering[dtype](
            counts^, method=String(args[12]), n_components=Int(args[15]),
            n_best=Int(args[16]), svd_method=String(args[6]),
            n_svd_vecs=Optional[Int](ncv) if ncv != -1 else None,
            mini_batch=args[8] == "1", init=init^,
            n_init=Int(args[10]), random_state=0,
        )
        _ = biclustering.fit(x)
        def report(i: Int) raises {imm biclustering, imm x} -> Tuple[
            NDArray[DType.int64], NDArray[DType.int64], NDArray[dtype], Int, Int,
        ]:
            var indices = biclustering.get_indices(i)
            var shape = biclustering.get_shape(i)
            return (indices[0].view(), indices[1].view(), biclustering.get_submatrix(i, x), shape[0], shape[1])

        _print_result(
            x, biclustering.row_labels_, biclustering.column_labels_, biclustering.n_features_in_,
            biclustering.biclusters_(), report,
        )
    else:
        var model = SpectralCoclustering[dtype](
            Int(args[5]), svd_method=String(args[6]),
            n_svd_vecs=Optional[Int](ncv) if ncv >= 0 else None,
            mini_batch=args[8] == "1", init=init^, n_init=Int(args[10]), random_state=0,
        )
        _ = model.fit(x)
        def report_cocluster(i: Int) raises {imm model, imm x} -> Tuple[
            NDArray[DType.int64], NDArray[DType.int64], NDArray[dtype], Int, Int,
        ]:
            var indices = model.get_indices(i)
            var shape = model.get_shape(i)
            return (indices[0].view(), indices[1].view(), model.get_submatrix(i, x), shape[0], shape[1])

        _print_result(
            x, model.row_labels_, model.column_labels_, model.n_features_in_,
            model.biclusters_(), report_cocluster,
        )


def _print_result[
    dtype: DType, Report: def(Int) raises -> Tuple[
        NDArray[DType.int64], NDArray[DType.int64], NDArray[dtype], Int, Int,
    ],
](
    x: NDArray[dtype], row_labels: NDArray[DType.int64], col_labels: NDArray[DType.int64],
    features: Int, masks: Tuple[NDArray[DType.bool], NDArray[DType.bool]], report: Report,
) raises:
    var rows = x.shape[0]
    var cols = x.shape[1]
    print("FEATURES", features)
    for i in range(rows):
        print("ROW", row_labels.unsafe_get(i))
    for i in range(cols):
        print("COL", col_labels.unsafe_get(i))
    for i in range(masks[0].shape[0]):
        var result = report(i)
        ref sub = result[2]
        print("SHAPE", i, result[3], result[4])
        for r in range(rows):
            print("RM", i, Int(Bool(masks[0].unsafe_get(i * rows + r))))
        for c in range(cols):
            print("CM", i, Int(Bool(masks[1].unsafe_get(i * cols + c))))
        for r in range(result[0].size):
            print("RI", i, result[0].unsafe_get(r))
        for c in range(result[1].size):
            print("CI", i, result[1].unsafe_get(c))
        for j in range(sub.size):
            print("SUB", i, Float64(sub.unsafe_get(j)))


def main() raises:
    var args = argv()
    if args[1] == "contracts":
        _contracts[DType.float32]()
        _contracts[DType.float64]()
        _checkerboard_contracts[DType.float32]()
        _checkerboard_contracts[DType.float64]()
    elif args[1] == "float32":
        _print_fit[DType.float32]()
    else:
        _print_fit[DType.float64]()
