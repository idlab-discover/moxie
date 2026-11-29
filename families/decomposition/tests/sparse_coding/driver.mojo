"""Exercise functional and estimator coding against the pinned oracle."""
from std.sys import argv
from std.testing import assert_equal
from moxie.decomposition import SparseCoder, sparse_encode
from moxie.decomposition_serialization import SparseCoderSchema
from moxie.serialization import dumps, loads
from numojo import NDArray, NDArrayStrides, Shape
from decomposition_testing import read_matrix, emit


def evaluate[dtype: DType]() raises:
    comptime Schema = SparseCoderSchema[dtype]
    var a = argv()
    var x = read_matrix[dtype](String(a[2]))
    var d = read_matrix[dtype](String(a[3]))
    var algorithm = String(a[7])
    var alpha: Optional[Float64] = None
    if Float64(String(a[8])) >= 0:
        alpha = Float64(String(a[8]))
    var positive = Int(a[9]) != 0
    var split = Int(a[10]) != 0
    var max_iter = Int(a[11])
    var cov: Optional[NDArray[dtype]] = None
    var gram: Optional[NDArray[dtype]] = None
    var init: Optional[NDArray[dtype]] = None
    var cov_layout = Int(a[12])
    if cov_layout != 0:
        var matrix = read_matrix[dtype](String(a[4]))
        if cov_layout == 2:
            assert_equal(matrix.shape, Shape(d.shape[0], 1))
            cov = matrix.view_with_layout(
                Shape(d.shape[0]), NDArrayStrides(matrix.strides[0]), matrix.offset,
            )
        else:
            cov = matrix^
    if Int(a[13]) != 0:
        gram = read_matrix[dtype](String(a[5]))
    if Int(a[14]) != 0:
        init = read_matrix[dtype](String(a[6]))
    var count: Optional[Int] = None
    if len(a) > 15 and Int(a[15]) > 0:
        count = Int(a[15])
    var code = sparse_encode(x, d, cov=cov, gram=gram, init=init, algorithm=algorithm,
        alpha=alpha, positive=positive, max_iter=max_iter, n_nonzero_coefs=count)
    assert_equal(code.shape, Shape(x.shape[0], d.shape[0]))
    emit("functional", code)
    var m = SparseCoder[dtype](d, transform_algorithm=algorithm, transform_alpha=alpha,
        positive_code=positive, split_sign=split, transform_max_iter=max_iter,
        transform_n_nonzero_coefs=count)
    m = Schema.decode(loads(dumps(Schema.encode(m))))
    var z: NDArray[dtype] = m.transform(x)
    assert_equal(z.shape, Shape(x.shape[0], d.shape[0] * (2 if split else 1)))
    emit("code", z)
    emit("inverse", m.inverse_transform(z))
    emit("fit", m.fit_transform(x))
    m = Schema.decode(loads(dumps(Schema.encode(m))))
    emit("restored_fit", m.transform(x))


def main() raises:
    if argv()[1] == "f32": evaluate[DType.float32]()
    else: evaluate[DType.float64]()
