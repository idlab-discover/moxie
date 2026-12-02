from numojo import Shape, zeros, NDArrayStrides
from moxie._linalg import qr, svd
from std.testing import assert_true, assert_equal
from std.math import abs


def check[dtype: DType]() raises:
    for m in range(5):
        for n in range(5):
            var a = zeros[dtype](Shape(m, n))
            for i in range(m):
                for j in range(n):
                    a.unsafe_set(i*n+j, SIMD[dtype, 1]((i+1)*(j+1) + (2 if i == j else 0)))
            var f = svd(a)
            var u = f.u()
            var s = f.singular_values()
            var vt = f.vt()
            var qf = qr(a)
            var q = qf.q()
            var r = qf.r()
            var p = qf.permutation()
            for i in range(m):
                for j in range(n):
                    var x: Float64 = 0
                    var y: Float64 = 0
                    for k in range(min(m,n)):
                        x += Float64(u.unsafe_get(i*min(m,n)+k))*Float64(s.unsafe_get(k))*Float64(vt.unsafe_get(k*n+j))
                        y += Float64(q.unsafe_get(i*min(m,n)+k))*Float64(r.unsafe_get(k*n+j))
                    assert_true(abs(x-Float64(a.unsafe_get(i*n+j))) < 1e-4)
                    assert_true(abs(y-Float64(a.unsafe_get(i*n+p[j]))) < 1e-4)
    print("PASS spectral", dtype)


def contracts[dtype: DType]() raises:
    var a = zeros[dtype](Shape(4, 4))
    a.unsafe_set(15, 3)
    a.unsafe_set(5, 2)
    var view = a.view_with_layout(Shape(2, 2), NDArrayStrides(-8, -2), 15)
    var f = svd(view)
    var q = qr(view)
    var copy = f.copy()
    var qcopy = q.copy()
    var snapshot = f.singular_values()
    snapshot.unsafe_set(0, 99)
    a.unsafe_set(15, 100)
    assert_equal(copy.singular_values().unsafe_get(0), 3)
    assert_equal(qcopy.rank(rtol=0, atol=2), 1)
    assert_equal(q.rank(rtol=1, atol=0), 0)
    var bad = zeros[dtype](Shape(2, 2))
    bad.unsafe_set(0, 1)
    bad.unsafe_set(1, 1)
    bad.unsafe_set(3, 1)
    var caught = False
    try:
        _ = svd(bad, max_sweeps=0)
    except err:
        assert_equal(err.kind, "nonconvergence")
        assert_equal(err.index, 0)
        caught = True
    assert_true(caught)
    assert_equal(bad.unsafe_get(0), 1)
    bad.unsafe_set(1, SIMD[dtype, 1](Float64("nan")))
    caught = False
    try:
        _ = svd(bad)
    except err:
        assert_equal(err.kind, "nonfinite_input")
        caught = True
    assert_true(caught)
    caught = False
    try:
        _ = qr(bad)
    except err:
        assert_equal(err.kind, "nonfinite_input")
        caught = True
    assert_true(caught)
    var extremes = zeros[dtype](Shape(2, 2))
    var large: Float64 = 1e25 if dtype == DType.float32 else 1e200
    extremes.unsafe_set(0, SIMD[dtype, 1](large))
    extremes.unsafe_set(3, SIMD[dtype, 1](1 / large))
    var ef = svd(extremes)
    assert_true(abs(Float64(ef.singular_values().unsafe_get(1)) * large - 1) < 1e-6)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    contracts[DType.float32]()
    contracts[DType.float64]()
