"""Native storage, ownership, solve modes and failure contracts."""
from numojo import NDArray, Shape, NDArrayStrides, zeros
from std.testing import assert_equal, assert_true
from moxie._linalg import (
    cholesky,
    CholeskyFactor,
    triangular_solve,
    triangular_solve_inplace,
    compact_copy,
)


def close[dtype: DType](actual: SIMD[dtype, 1], expected: Float64) raises:
    var tolerance: Float64 = 2e-6 if dtype == DType.float32 else 2e-14
    assert_true(
        abs(Float64(actual) - expected) <= tolerance * max(1.0, abs(expected))
    )


def surviving_view[dtype: DType]() raises -> NDArray[dtype]:
    var owner = zeros[dtype](Shape(2))
    owner.unsafe_set(0, 7)
    return owner.view()


def storage[dtype: DType]() raises:
    var survivor = surviving_view[dtype]()
    assert_equal(survivor.unsafe_get(0), 7)
    var backing = zeros[dtype](Shape(4, 4))
    backing.unsafe_set(15, 4)
    backing.unsafe_set(13, 2)
    backing.unsafe_set(7, 2)
    backing.unsafe_set(5, 5)
    var view = backing.view_with_layout(Shape(2, 2), NDArrayStrides(-8, -2), 15)
    var copied = compact_copy(view)
    assert_equal(copied.size, 4)
    assert_equal(copied.offset, 0)
    assert_equal(copied.strides[0], 2)
    var f = cholesky(view)
    var tb = zeros[dtype](Shape(2))
    tb.unsafe_set(0, 4)
    tb.unsafe_set(1, 12)
    var tx = triangular_solve(view, tb)
    close(tx.unsafe_get(0), 1)
    close(tx.unsafe_get(1), 2)
    tb.unsafe_set(0, 8)
    tb.unsafe_set(1, 10)
    tx = triangular_solve(view, tb, transpose=True)
    close(tx.unsafe_get(0), 1)
    close(tx.unsafe_get(1), 2)
    view.unsafe_set(0, 100)
    assert_equal(backing.unsafe_get(15), 100)
    assert_equal(copied.unsafe_get(0), 4)
    var l = f.lower_factor()
    close(l.unsafe_get(0), 2)
    close(l.unsafe_get(2), 1)
    close(l.unsafe_get(3), 2)
    l.unsafe_set(0, -99)
    var snapshot = f.lower_factor()
    close(snapshot.unsafe_get(0), 2)
    var moved = f^
    var deep = moved.copy()
    var y = zeros[dtype](Shape(2))
    y.unsafe_set(0, 8)
    y.unsafe_set(1, 12)
    close(deep.solve(y).unsafe_get(1), 2)
    var rhs_backing = zeros[dtype](Shape(4))
    rhs_backing.unsafe_set(3, 8)
    rhs_backing.unsafe_set(1, 12)
    var rhs = rhs_backing.view_with_layout(Shape(2), NDArrayStrides(-2), 3)
    var solution = moved.solve(rhs)
    assert_equal(solution.ndim, 1)
    close(solution.unsafe_get(0), 1)
    close(solution.unsafe_get(1), 2)
    assert_equal(rhs_backing.unsafe_get(3), 8)
    # Positive-stride view, with nonzero offset.
    var positive = backing.view_with_layout(
        Shape(2, 2), NDArrayStrides(8, 2), 5
    )
    var materialized = compact_copy(positive)
    assert_equal(materialized.unsafe_get(0), 5)
    assert_equal(materialized.unsafe_get(3), 100)


def modes[dtype: DType]() raises:
    var poison = SIMD[dtype, 1](Float64("nan"))
    for low in range(2):
        for trans in range(2):
            for unit in range(2):
                var lower = low == 1
                var transpose = trans == 1
                var unit_diagonal = unit == 1
                var a = zeros[dtype](Shape(2, 2))
                a.unsafe_set(0, poison if unit_diagonal else SIMD[dtype, 1](2))
                a.unsafe_set(3, poison if unit_diagonal else SIMD[dtype, 1](3))
                a.unsafe_set(1, poison if lower else SIMD[dtype, 1](1))
                a.unsafe_set(2, SIMD[dtype, 1](1) if lower else poison)
                var forward = lower != transpose
                var b = zeros[dtype](Shape(2, 2))
                var d0 = 1 if unit_diagonal else 2
                var d1 = 1 if unit_diagonal else 3
                # Known X = [[1,2],[2,-1]], form op(T) X analytically.
                b.unsafe_set(0, SIMD[dtype, 1](d0 + (0 if forward else 2)))
                b.unsafe_set(1, SIMD[dtype, 1](2 * d0 - (0 if forward else 1)))
                b.unsafe_set(2, SIMD[dtype, 1](2 * d1 + (1 if forward else 0)))
                b.unsafe_set(3, SIMD[dtype, 1](-d1 + (2 if forward else 0)))
                var x = triangular_solve(
                    a,
                    b,
                    lower=lower,
                    transpose=transpose,
                    unit_diagonal=unit_diagonal,
                )
                close(x.unsafe_get(0), 1)
                close(x.unsafe_get(1), 2)
                close(x.unsafe_get(2), 2)
                close(x.unsafe_get(3), -1)
                triangular_solve_inplace(
                    a,
                    b,
                    lower=lower,
                    transpose=transpose,
                    unit_diagonal=unit_diagonal,
                )
                for i in range(4):
                    assert_equal(x.unsafe_get(i), b.unsafe_get(i))


def factors[dtype: DType]() raises:
    var a = zeros[dtype](Shape(2, 2))
    a.unsafe_set(0, 4)
    a.unsafe_set(1, SIMD[dtype, 1](Float64("nan")))
    a.unsafe_set(2, 2)
    a.unsafe_set(3, 5)
    var factor = cholesky(a)
    # Mojo 1.0 requires an explicit handler for this typed-raising constructor
    # when the enclosing function raises the generic Error type.
    try:
        var direct = CholeskyFactor[dtype](a)
        assert_equal(direct.order(), 2)
    except err:
        raise Error("direct factor construction failed: " + String(err))
    var b = zeros[dtype](Shape(2, 2))
    b.unsafe_set(0, 8)
    b.unsafe_set(1, 2)
    b.unsafe_set(2, 12)
    b.unsafe_set(3, 13)
    var x = factor.solve(b)
    close(x.unsafe_get(0), 1)
    close(x.unsafe_get(1), -1)
    close(x.unsafe_get(2), 2)
    close(x.unsafe_get(3), 3)
    assert_equal(b.unsafe_get(0), 8)
    factor.solve_inplace(b)
    for i in range(4):
        assert_equal(x.unsafe_get(i), b.unsafe_get(i))
    a.unsafe_set(1, 2)
    a.unsafe_set(2, SIMD[dtype, 1](Float64("nan")))
    var upper = cholesky(a, lower=False)
    var l = upper.lower_factor()
    close(l.unsafe_get(3), 2)
    # Empty matrices and zero RHS columns preserve shape.
    var empty = zeros[dtype](Shape(0, 0))
    var ef = cholesky(empty)
    var eb = zeros[dtype](Shape(0, 3))
    var ex = ef.solve(eb)
    assert_equal(ex.shape[1], 3)
    var ev = zeros[dtype](Shape(0))
    assert_equal(triangular_solve(empty, ev).ndim, 1)
    var no_rhs = zeros[dtype](Shape(2, 0))
    assert_equal(factor.solve(no_rhs).size, 0)
    factor.solve_inplace(no_rhs)
    # Extreme diagonal scales and nearly singular positive diagonal.
    var scale: Float64 = 1e30 if dtype == DType.float32 else 1e200
    a.unsafe_set(0, SIMD[dtype, 1](scale))
    a.unsafe_set(1, 0)
    a.unsafe_set(2, 0)
    a.unsafe_set(3, SIMD[dtype, 1](1 / scale))
    var extreme = cholesky(a)
    var rhs = zeros[dtype](Shape(2))
    rhs.unsafe_set(0, a.unsafe_get(0))
    rhs.unsafe_set(1, a.unsafe_get(3))
    var result = extreme.solve(rhs)
    close(result.unsafe_get(0), 1)
    close(result.unsafe_get(1), 1)


def failures[dtype: DType]() raises:
    var a = zeros[dtype](Shape(2, 2))
    a.unsafe_set(0, 1)
    a.unsafe_set(2, 2)
    a.unsafe_set(3, 1)
    var count = 0
    try:
        _ = cholesky(a)
    except err:
        assert_equal(err.kind, "not_positive_definite")
        assert_equal(err.index, 1)
        count += 1
    assert_equal(a.unsafe_get(2), 2)
    a.unsafe_set(2, 0)
    var f = cholesky(a)
    var b = zeros[dtype](Shape(2))
    b.unsafe_set(0, 4)
    a.unsafe_set(3, 0)
    try:
        triangular_solve_inplace(a, b)
    except err:
        assert_equal(err.kind, "singular")
        assert_equal(err.index, 1)
        count += 1
    assert_equal(b.unsafe_get(0), 4)
    a.unsafe_set(3, 1)
    var shared = b.view()
    try:
        f.solve_inplace(b)
    except err:
        assert_equal(err.kind, "alias")
        count += 1
    try:
        f.solve_inplace(shared)
    except err:
        assert_true(err.kind == "alias" or err.kind == "layout")
        count += 1
    var wrong = zeros[dtype](Shape(3))
    try:
        _ = f.solve(wrong)
    except err:
        assert_equal(err.kind, "shape")
        count += 1
    try:
        _ = cholesky(b)
    except err:
        assert_equal(err.kind, "shape")
        count += 1
    a.unsafe_set(2, SIMD[dtype, 1](Float64("inf")))
    try:
        _ = cholesky(a)
    except err:
        assert_equal(err.kind, "nonfinite_input")
        count += 1
    b.unsafe_set(0, SIMD[dtype, 1](Float64("nan")))
    try:
        _ = f.solve(b)
    except err:
        assert_equal(err.kind, "nonfinite_input")
        count += 1
    # Finite tiny diagonal / huge RHS produces an explicit output failure.
    var tiny = zeros[dtype](Shape(1, 1))
    var huge = zeros[dtype](Shape(1))
    var small: Float64 = 1e-30 if dtype == DType.float32 else 1e-200
    tiny.unsafe_set(0, SIMD[dtype, 1](small))
    huge.unsafe_set(0, SIMD[dtype, 1](1 / small))
    try:
        _ = triangular_solve(tiny, huge)
    except err:
        assert_equal(err.kind, "nonfinite_output")
        count += 1
    assert_equal(huge.unsafe_get(0), SIMD[dtype, 1](1 / small))
    assert_equal(count, 9)


def main() raises:
    storage[DType.float32]()
    storage[DType.float64]()
    modes[DType.float32]()
    modes[DType.float64]()
    factors[DType.float32]()
    factors[DType.float64]()
    failures[DType.float32]()
    failures[DType.float64]()
    print(
        "PASS native storage, ownership, factor reuse, triangular modes and"
        " failures (both dtypes)"
    )
