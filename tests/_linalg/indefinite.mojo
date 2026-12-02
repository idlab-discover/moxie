from numojo import Shape, zeros, NDArrayStrides
from moxie._linalg import symmetric_indefinite
from std.testing import assert_equal, assert_true
from std.math import abs


def check[dtype: DType]() raises:
    var a = zeros[dtype](Shape(3,3))
    # Requires permutation then a 2x2 pivot.
    a.unsafe_set(0, 2)
    a.unsafe_set(5, 4)
    a.unsafe_set(7, 4)
    var f = symmetric_indefinite(a)
    assert_equal(f.blocks()[0], 2)
    assert_true(not f.is_singular())
    var b = zeros[dtype](Shape(3,2))
    b.unsafe_set(0,2)
    b.unsafe_set(1,4)
    b.unsafe_set(2,12)
    b.unsafe_set(3,24)
    b.unsafe_set(4,8)
    b.unsafe_set(5,16)
    var x = f.solve(b)
    for i in range(3):
        assert_equal(x.unsafe_get(2*i),SIMD[dtype,1](i+1))
        assert_equal(x.unsafe_get(2*i+1),SIMD[dtype,1](2*(i+1)))
    var copy = f.copy()
    var l = f.lower_factor()
    l.unsafe_set(0,99)
    a.unsafe_set(0,99)
    assert_equal(copy.solve(b).unsafe_get(0),1)
    var z = zeros[dtype](Shape(2,2))
    var singular = symmetric_indefinite(z)
    assert_true(singular.is_singular())
    assert_equal(singular.singular_index(),0)
    var rhs = zeros[dtype](Shape(2))
    var caught = False
    try:
        _ = singular.solve(rhs)
    except err:
        assert_equal(err.kind,"singular")
        caught = True
    assert_true(caught)
    var empty = zeros[dtype](Shape(0,0))
    var ef = symmetric_indefinite(empty)
    var eb = zeros[dtype](Shape(0))
    assert_equal(ef.solve(eb).size,0)
    assert_true(not ef.is_singular())
    var backing = zeros[dtype](Shape(4,4))
    backing.unsafe_set(15,2)
    backing.unsafe_set(13,1)
    backing.unsafe_set(7,SIMD[dtype,1](Float64("nan")))
    backing.unsafe_set(5,-2)
    var view = backing.view_with_layout(Shape(2,2),NDArrayStrides(-8,-2),15)
    var vf = symmetric_indefinite(view,lower=False)
    var rb = zeros[dtype](Shape(4))
    rb.unsafe_set(3,4)
    rb.unsafe_set(1,-3)
    var rv = rb.view_with_layout(Shape(2),NDArrayStrides(-2),3)
    var xx = vf.solve(rv)
    assert_true(abs(Float64(xx.unsafe_get(0))-1)<1e-6)
    assert_true(abs(Float64(xx.unsafe_get(1))-2)<1e-6)
    print("PASS indefinite",dtype)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
