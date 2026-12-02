"""NNLS contracts: SciPy documentation cases, dtypes, strides, budgets, errors."""
from moxie._optimize import nnls, NNLSResult
from numojo import NDArray, Shape, zeros, NDArrayStrides
from std.math import sqrt, nan
from std.testing import assert_equal, assert_true, assert_false, assert_raises, assert_almost_equal


def matrix[dtype: DType](rows: Int, cols: Int, values: List[Float64]) raises -> NDArray[dtype]:
    var a = zeros[dtype](Shape(rows, cols))
    for i in range(rows * cols):
        a.unsafe_set(i, values[i].cast[dtype]())
    return a^


def vector[dtype: DType](values: List[Float64]) raises -> NDArray[dtype]:
    var a = zeros[dtype](Shape(len(values)))
    for i in range(len(values)):
        a.unsafe_set(i, values[i].cast[dtype]())
    return a^


def documented[dtype: DType]() raises:
    # scipy.optimize.nnls docstring examples.
    var A = matrix[dtype](3, 2, [1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    var result = nnls(A, vector[dtype]([2.0, 1.0, 1.0]))
    assert_true(result.converged())
    assert_almost_equal(Float64(result.x.unsafe_get(0)), 1.5, atol=1e-6)
    assert_almost_equal(Float64(result.x.unsafe_get(1)), 1.0, atol=1e-6)
    assert_almost_equal(result.rnorm, 0.7071067811865475, atol=1e-6)
    var negative = nnls(A, vector[dtype]([-1.0, -1.0, -1.0]))
    assert_equal(Float64(negative.x.unsafe_get(0)), 0.0)
    assert_equal(Float64(negative.x.unsafe_get(1)), 0.0)
    assert_almost_equal(negative.rnorm, sqrt(3.0), atol=1e-6)
    assert_equal(negative.iterations, 0)
    # (1, 1): y=-2 -> x=0; y=2 -> x=2 (least-squares fixture from the handoff).
    var one = matrix[dtype](1, 1, [1.0])
    assert_equal(Float64(nnls(one, vector[dtype]([-2.0])).x.unsafe_get(0)), 0.0)
    assert_equal(Float64(nnls(one, vector[dtype]([2.0])).x.unsafe_get(0)), 2.0)
    # Column vector b is accepted.
    var column = matrix[dtype](3, 1, [2.0, 1.0, 1.0])
    assert_almost_equal(Float64(nnls(A, column).x.unsafe_get(0)), 1.5, atol=1e-6)


def active_constraint[dtype: DType]() raises:
    # Unconstrained solution is x = [2, -1]; the constrained optimum is x = [c, 0].
    var A = matrix[dtype](3, 2, [1.0, 1.0, 1.0, 2.0, 1.0, 3.0])
    var b = vector[dtype]([1.0, 0.0, -1.0])
    var result = nnls(A, b)
    assert_true(result.converged())
    assert_equal(Float64(result.x.unsafe_get(1)), 0.0)
    assert_almost_equal(Float64(result.x.unsafe_get(0)), 0.0, atol=1e-6)
    # Strided (reversed rows) view equals the materialized reversal.
    var reversed = A.view_with_layout(Shape(3, 2), NDArrayStrides(-2, 1), 4)
    var rb = b.view_with_layout(Shape(3), NDArrayStrides(-1), 2)
    var direct = nnls(matrix[dtype](3, 2, [1.0, 3.0, 1.0, 2.0, 1.0, 1.0]), vector[dtype]([-1.0, 0.0, 1.0]))
    var viewed = nnls(reversed, rb)
    assert_equal(Float64(viewed.x.unsafe_get(0)), Float64(direct.x.unsafe_get(0)))
    assert_equal(viewed.iterations, direct.iterations)


def degenerate[dtype: DType]() raises:
    # Empty column set.
    var empty = nnls(zeros[dtype](Shape(2, 0)), vector[dtype]([3.0, 4.0]))
    assert_equal(empty.x.shape[0], 0)
    assert_almost_equal(empty.rnorm, 5.0, atol=1e-6)
    # Zero matrix: dual vector is zero, x = 0 immediately.
    var zero = nnls(zeros[dtype](Shape(2, 2)), vector[dtype]([1.0, 1.0]))
    assert_equal(Float64(zero.x.unsafe_get(0)), 0.0)
    assert_equal(zero.status, 1)
    # Duplicate (rank-deficient) columns: residual still minimal.
    var dup = nnls(matrix[dtype](2, 2, [1.0, 1.0, 1.0, 1.0]), vector[dtype]([2.0, 2.0]))
    assert_almost_equal(Float64(dup.x.unsafe_get(0)) + Float64(dup.x.unsafe_get(1)), 2.0, atol=1e-5)
    assert_almost_equal(dup.rnorm, 0.0, atol=1e-5)


def failures[dtype: DType]() raises:
    var A = matrix[dtype](3, 2, [1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    with assert_raises():
        _ = nnls(A, vector[dtype]([1.0, 2.0]))
    with assert_raises():
        _ = nnls(vector[dtype]([1.0, 2.0]), vector[dtype]([1.0, 2.0]))
    with assert_raises():
        _ = nnls(A, matrix[dtype](3, 2, [1.0, 0.0, 1.0, 0.0, 0.0, 1.0]))
    with assert_raises():
        _ = nnls(A, vector[dtype]([1.0, nan[DType.float64](), 1.0]))
    with assert_raises():
        _ = nnls(A, vector[dtype]([1.0, 1.0, 1.0]), max_iterations=Optional(-1))
    # A budget of one inner pass is exhausted before the first feasibility test.
    var limited = nnls(A, vector[dtype]([2.0, 1.0, 1.0]), max_iterations=Optional(1))
    assert_equal(limited.status, 3)
    assert_false(limited.converged())
    # Inputs are unchanged.
    assert_equal(Float64(A.unsafe_get(0)), 1.0)


def main() raises:
    documented[DType.float32]()
    documented[DType.float64]()
    active_constraint[DType.float32]()
    active_constraint[DType.float64]()
    degenerate[DType.float32]()
    degenerate[DType.float64]()
    failures[DType.float32]()
    failures[DType.float64]()
    print("nnls contracts passed: documented cases, dtypes, strides, degenerate inputs, budgets, errors")
