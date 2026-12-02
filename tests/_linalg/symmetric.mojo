from numojo import Shape, zeros, NDArrayStrides
from moxie._linalg import symmetric_eigh, symmetric_pinv
from std.testing import assert_equal, assert_true
from std.math import abs


def check[dtype: DType]() raises:
    for n in range(5):
        var zero = zeros[dtype](Shape(n, n))
        var f = symmetric_eigh(zero)
        var inv = f.pseudoinverse(rtol=0, atol=0)
        assert_equal(inv.rank, 0)
        assert_equal(inv.matrix.size, n*n)
    var backing = zeros[dtype](Shape(4, 4))
    backing.unsafe_set(15, -2)
    backing.unsafe_set(5, 2)
    backing.unsafe_set(13, SIMD[dtype, 1](Float64("nan")))
    var a = backing.view_with_layout(Shape(2,2), NDArrayStrides(-8,-2),15)
    var f = symmetric_eigh(a)
    var copy = f.copy()
    var v = f.eigenvalues()
    assert_equal(v.unsafe_get(0), -2)
    assert_equal(v.unsafe_get(1), 2)
    v.unsafe_set(0, 999)
    assert_equal(copy.eigenvalues().unsafe_get(0), -2)
    var inv = copy.pseudoinverse(rtol=0,atol=0)
    assert_equal(inv.rank,2)
    assert_equal(inv.matrix.unsafe_get(0),-0.5)
    assert_equal(inv.matrix.unsafe_get(3),0.5)
    assert_equal(f.pseudoinverse(rtol=1,atol=0).rank,0)
    assert_equal(f.pseudoinverse(rtol=0,atol=2).rank,0)
    assert_equal(f.pseudoinverse(rtol=0,atol=1.999).rank,2)
    var upper = zeros[dtype](Shape(2,2))
    upper.unsafe_set(1, 1)
    upper.unsafe_set(2, SIMD[dtype, 1](Float64("nan")))
    var uf = symmetric_eigh(upper,lower=False)
    # Implicit QL rounds [[0, 1], [1, 0]] to within a few ulp of -1 and 1.
    var ulps = 4e-7 if dtype == DType.float32 else 4e-16
    assert_true(abs(Float64(uf.eigenvalues().unsafe_get(0)) + 1) < ulps)
    assert_true(abs(Float64(uf.eigenvalues().unsafe_get(1)) - 1) < ulps)
    var pinv = symmetric_pinv(upper,rtol=0,atol=0,lower=False)
    assert_true(abs(Float64(pinv.matrix.unsafe_get(1))-1)<2e-6)
    var caught = False
    try:
        _ = symmetric_eigh(upper,lower=False,max_sweeps=0)
    except err:
        assert_equal(err.kind,"nonconvergence")
        caught = True
    assert_true(caught)
    caught = False
    try:
        _ = symmetric_eigh(upper)
    except err:
        assert_equal(err.kind,"nonfinite_input")
        caught = True
    assert_true(caught)
    caught = False
    try:
        _ = f.pseudoinverse(rtol=0,atol=-1)
    except err:
        assert_equal(err.kind,"invalid_tolerance")
        caught = True
    assert_true(caught)
    print("PASS symmetric eigen/pseudoinverse",dtype)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
