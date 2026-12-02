from numojo import Shape, zeros, NDArrayStrides
from moxie._linalg import least_squares, svd
from std.testing import assert_equal, assert_true
from std.math import abs, sqrt


def check[dtype: DType]() raises:
    var a = zeros[dtype](Shape(1, 2))
    a.unsafe_set(0, 1)
    a.unsafe_set(1, 1)
    var b = zeros[dtype](Shape(1))
    b.unsafe_set(0, 2)
    var factor = svd(a)
    var result = factor.solve(b, rtol=0, atol=0)
    assert_equal(result.rank, 1)
    assert_equal(result.solution.ndim, 1)
    assert_true(abs(Float64(result.solution.unsafe_get(0))-1) < 2e-6)
    assert_true(abs(Float64(result.solution.unsafe_get(1))-1) < 2e-6)
    assert_true(abs(Float64(factor.singular_values().unsafe_get(0))-sqrt(Float64(2))) < 2e-6)
    var cutoff = factor.solve(b, rtol=1, atol=0)
    assert_equal(cutoff.rank, 0)
    assert_equal(cutoff.solution.unsafe_get(0), 0)
    for m in range(3):
        for n in range(3):
            for cols in range(3):
                var z = zeros[dtype](Shape(m, n))
                var rhs = zeros[dtype](Shape(m, cols))
                var zero = least_squares(z, rhs, rtol=0, atol=0)
                assert_equal(zero.rank, 0)
                assert_equal(zero.solution.shape[0], n)
                assert_equal(zero.solution.shape[1], cols)
    var diagonal = zeros[dtype](Shape(2, 2))
    diagonal.unsafe_set(0, 2)
    diagonal.unsafe_set(3, 1)
    var df = svd(diagonal)
    var backing = zeros[dtype](Shape(4, 4))
    backing.unsafe_set(15, 4)
    backing.unsafe_set(13, 8)
    backing.unsafe_set(7, 3)
    backing.unsafe_set(5, 6)
    var rhs = backing.view_with_layout(Shape(2, 2), NDArrayStrides(-8, -2), 15)
    var multi = df.solve(rhs, rtol=0, atol=1)
    assert_equal(multi.rank, 1)
    assert_equal(multi.cutoff, 1)
    assert_equal(multi.solution.unsafe_get(0), 2)
    assert_equal(multi.solution.unsafe_get(2), 0)
    var full = df.solve(rhs, rtol=0, atol=0.999)
    assert_equal(full.rank, 2)
    assert_equal(full.solution.unsafe_get(3), 6)
    assert_equal(backing.unsafe_get(15), 4)
    for mode in range(3):
        var caught = False
        var tolerance = -1.0 if mode == 0 else Float64("nan") if mode == 1 else Float64("inf")
        try:
            _ = df.solve(rhs, rtol=tolerance, atol=0)
        except err:
            assert_equal(err.kind, "invalid_tolerance")
            caught = True
        assert_true(caught)
    var overflow_cutoff = df.solve(rhs, rtol=1e308, atol=0)
    assert_equal(overflow_cutoff.rank, 0)
    print("PASS minimum norm", dtype)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
