from numojo import Shape, zeros
from moxie._linalg import cholesky, symmetric_indefinite, symmetric_slogdet
from std.math import log, abs, isinf
from std.testing import assert_true, assert_equal


def check[dtype: DType]() raises:
    var empty = zeros[dtype](Shape(0,0))
    var ec = cholesky(empty).slogdet()
    var ei = symmetric_indefinite(empty).slogdet()
    assert_equal(ec.sign,1)
    assert_equal(ec.logabsdet,0)
    assert_equal(ei.sign,1)
    assert_equal(ei.logabsdet,0)
    var a = zeros[dtype](Shape(2,2))
    var zero = symmetric_slogdet(a)
    assert_equal(zero.sign,0)
    assert_true(isinf(zero.logabsdet) and zero.logabsdet < 0)
    for small in range(2):
        var scale: Float64 = 1e25 if dtype == DType.float32 else 1e200
        if small:
            scale = 1 / scale
        a.unsafe_set(0,SIMD[dtype,1](scale))
        a.unsafe_set(3,SIMD[dtype,1](scale))
        a.unsafe_set(1,0)
        a.unsafe_set(2,0)
        var positive = cholesky(a).slogdet()
        var indefinite = symmetric_indefinite(a).slogdet()
        assert_equal(positive.sign,1)
        assert_true(abs(positive.logabsdet-2*log(scale)) < 1e-6)
        assert_true(abs(indefinite.logabsdet-2*log(scale)) < 1e-6)
        a.unsafe_set(0,0)
        a.unsafe_set(3,0)
        a.unsafe_set(2,SIMD[dtype,1](scale))
        var saddle = symmetric_slogdet(a)
        assert_equal(saddle.sign,-1)
        assert_true(abs(saddle.logabsdet-2*log(scale)) < 1e-6)
    print("PASS signed log determinant",dtype)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
