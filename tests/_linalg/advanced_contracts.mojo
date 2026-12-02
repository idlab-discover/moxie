"""Representation failures, rank boundaries and immutable failed calls."""
from numojo import Shape, zeros, NDArrayStrides
from moxie._linalg import qr, svd, least_squares, symmetric_eigh, symmetric_indefinite
from std.math import abs
from std.testing import assert_equal, assert_true


def check[dtype: DType]() raises:
    var a = zeros[dtype](Shape(2,2))
    var large: Float64 = 3e38 if dtype == DType.float32 else 1.3e308
    for i in range(4):
        a.unsafe_set(i, SIMD[dtype,1](large))
    for operation in range(3):
        var caught = False
        try:
            if operation == 0:
                _ = svd(a)
            elif operation == 1:
                _ = qr(a)
            else:
                _ = symmetric_eigh(a)
        except err:
            assert_equal(err.kind,"nonfinite_output")
            caught = True
        assert_true(caught)
        assert_equal(a.unsafe_get(0),SIMD[dtype,1](large))
    a.unsafe_set(3,SIMD[dtype,1](-large))
    var caught = False
    try:
        _ = symmetric_indefinite(a)
    except err:
        assert_equal(err.kind,"nonfinite_output")
        caught = True
    assert_true(caught)
    var tiny: Float64 = 1e-38 if dtype == DType.float32 else 1e-300
    var small = zeros[dtype](Shape(1,1))
    var b = zeros[dtype](Shape(1))
    small.unsafe_set(0,SIMD[dtype,1](tiny))
    b.unsafe_set(0,SIMD[dtype,1](2*tiny))
    var result = least_squares(small,b,rtol=0,atol=0)
    assert_true(abs(Float64(result.solution.unsafe_get(0))-2)<2e-6)
    var diagonal = zeros[dtype](Shape(2,2))
    diagonal.unsafe_set(0,2)
    diagonal.unsafe_set(3,1)
    var rhs = zeros[dtype](Shape(2))
    rhs.unsafe_set(0,2)
    rhs.unsafe_set(1,1)
    var factor = svd(diagonal)
    assert_equal(factor.solve(rhs,rtol=0.5,atol=0).rank,1)
    assert_equal(factor.solve(rhs,rtol=0.499999,atol=0).rank,2)
    assert_equal(factor.solve(rhs,rtol=0.500001,atol=0).rank,1)
    var nan = SIMD[dtype,1](Float64("nan"))
    rhs.unsafe_set(0,nan)
    caught = False
    try:
        _ = factor.solve(rhs,rtol=0,atol=0)
    except err:
        assert_equal(err.kind,"nonfinite_input")
        caught = True
    assert_true(caught)
    var ifactor = symmetric_indefinite(diagonal)
    caught = False
    try:
        _ = ifactor.solve(rhs)
    except err:
        assert_equal(err.kind,"nonfinite_input")
        caught = True
    assert_true(caught)
    var wrong = zeros[dtype](Shape(3))
    caught = False
    try:
        _ = factor.solve(wrong,rtol=0,atol=0)
    except err:
        assert_equal(err.kind,"shape")
        caught = True
    assert_true(caught)
    var zero_columns = zeros[dtype](Shape(2,0))
    assert_equal(ifactor.solve(zero_columns).size,0)
    for i in range(4):
        diagonal.unsafe_set(i,1)
    var singular = symmetric_indefinite(diagonal)
    assert_true(singular.is_singular())
    var l = singular.lower_factor()
    var d = singular.diagonal_factor()
    var p = singular.permutation()
    for i in range(2):
        for j in range(2):
            var value: Float64 = 0
            for k in range(2):
                for h in range(2):
                    value += Float64(l.unsafe_get(i*2+k))*Float64(d.unsafe_get(k*2+h))*Float64(l.unsafe_get(j*2+h))
            assert_equal(value,Float64(diagonal.unsafe_get(p[i]*2+p[j])))
    comptime if dtype == DType.float64:
        var dynamic = zeros[DType.float64](Shape(2,2))
        dynamic.unsafe_set(0,1e100)
        dynamic.unsafe_set(1,1e-220)
        dynamic.unsafe_set(3,1e-220)
        var dynamic_factor = svd(dynamic)
        assert_true(abs(dynamic_factor.singular_values().unsafe_get(1)/1e-220-1)<1e-12)
    print("PASS advanced numerical contracts",dtype)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
