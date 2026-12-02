"""Krylov contracts: CG and LSQR against direct factorizations, limits, errors."""
from numojo import NDArray, Shape, zeros
from std.math import sqrt
from std.testing import assert_equal, assert_true, assert_raises, assert_almost_equal
from moxie._linalg import (
    LinearOperator, DenseOperator, conjugate_gradient, lsqr, cholesky, least_squares,
)


def random_matrix(m: Int, n: Int, seed: UInt64) raises -> NDArray[DType.float64]:
    var a = zeros[DType.float64](Shape(m, n))
    var state = seed
    for i in range(m * n):
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        a.unsafe_set(i, Float64(state % 1000003) / 500000.0 - 1.0)
    return a^


def column(a: NDArray[DType.float64], j: Int) raises -> NDArray[DType.float64]:
    var v = zeros[DType.float64](Shape(a.shape[0]))
    for i in range(a.shape[0]):
        v.unsafe_set(i, a.unsafe_get(i * a.shape[1] + j))
    return v^


struct Diagonal(LinearOperator):
    """Custom operator: diag(1..n); proves the trait boundary is matrix-free."""

    var n: Int

    def __init__(out self, n: Int):
        self.n = n

    def rows(self) -> Int:
        return self.n

    def columns(self) -> Int:
        return self.n

    def matvec(self, x: NDArray[DType.float64], mut y: NDArray[DType.float64]) raises:
        for i in range(self.n):
            y.unsafe_set(i, Float64(i + 1) * x.unsafe_get(i))

    def rmatvec(self, x: NDArray[DType.float64], mut y: NDArray[DType.float64]) raises:
        self.matvec(x, y)


def cg_contracts() raises:
    var n = 12
    var B = random_matrix(20, n, 3)
    var A = B.T() @ B
    for i in range(n):
        A.unsafe_set(i * n + i, A.unsafe_get(i * n + i) + 1.0)
    var b = column(random_matrix(n, 1, 5), 0)
    var result = conjugate_gradient(DenseOperator(A), b, rtol=1e-12)
    assert_equal(result.info, 0)
    assert_true(result.iterations <= 10 * n)
    var direct = cholesky(A).solve(b)
    for i in range(n):
        assert_almost_equal(result.solution.unsafe_get(i), direct.unsafe_get(i), atol=1e-9)
    var limited = conjugate_gradient(DenseOperator(A), b, rtol=1e-12, max_iterations=Optional(1))
    assert_equal(limited.info, 1)
    var zero = conjugate_gradient(DenseOperator(A), zeros[DType.float64](Shape(n)))
    assert_equal(zero.info, 0)
    assert_equal(zero.iterations, 0)
    var diag = conjugate_gradient(Diagonal(4), column(random_matrix(4, 1, 9), 0), rtol=1e-14)
    assert_equal(diag.info, 0)
    assert_true(diag.iterations <= 4)
    with assert_raises():
        _ = conjugate_gradient(DenseOperator(B), column(B, 0))
    with assert_raises():
        _ = conjugate_gradient(DenseOperator(A), zeros[DType.float64](Shape(3)))
    with assert_raises():
        _ = conjugate_gradient(DenseOperator(A), b, rtol=-1.0)


def lsqr_contracts() raises:
    # Tall least squares: agrees with the SVD minimum-norm solution.
    var A = random_matrix(30, 6, 11)
    var b = column(random_matrix(30, 1, 13), 0)
    var result = lsqr(DenseOperator(A), b, atol=1e-14, btol=1e-14, iteration_limit=Optional(200))
    var direct = least_squares(A, b, rtol=1e-15, atol=0.0)
    for i in range(6):
        assert_almost_equal(result.solution.unsafe_get(i), direct.solution.unsafe_get(i), atol=1e-9)
    assert_true(result.istop >= 1 and result.istop <= 2)
    # Damped: equals the augmented problem [A; damp I] x = [b; 0].
    var damp = 0.7
    var augmented = zeros[DType.float64](Shape(36, 6))
    var rhs = zeros[DType.float64](Shape(36))
    for i in range(30):
        rhs.unsafe_set(i, b.unsafe_get(i))
        for j in range(6):
            augmented.unsafe_set(i * 6 + j, A.unsafe_get(i * 6 + j))
    for j in range(6):
        augmented.unsafe_set((30 + j) * 6 + j, damp)
    var damped = lsqr(DenseOperator(A), b, damp=damp, atol=1e-14, btol=1e-14, iteration_limit=Optional(200))
    var reference = least_squares(augmented, rhs, rtol=1e-15, atol=0.0)
    for i in range(6):
        assert_almost_equal(damped.solution.unsafe_get(i), reference.solution.unsafe_get(i), atol=1e-9)
    assert_true(damped.r2norm >= damped.r1norm)
    # Wide: LSQR from x0 = 0 converges to the minimum-norm solution.
    var W = random_matrix(4, 9, 17)
    var bw = column(random_matrix(4, 1, 19), 0)
    var wide = lsqr(DenseOperator(W), bw, atol=1e-14, btol=1e-14, iteration_limit=Optional(100))
    var wide_ref = least_squares(W, bw, rtol=1e-15, atol=0.0)
    for i in range(9):
        assert_almost_equal(wide.solution.unsafe_get(i), wide_ref.solution.unsafe_get(i), atol=1e-9)
    # Exact zero solution, iteration limit and custom operator.
    var zero = lsqr(DenseOperator(A), zeros[DType.float64](Shape(30)))
    assert_equal(zero.istop, 0)
    assert_equal(zero.iterations, 0)
    var limited = lsqr(DenseOperator(A), b, atol=0.0, btol=0.0, iteration_limit=Optional(1))
    assert_equal(limited.istop, 7)
    assert_equal(limited.iterations, 1)
    var diag = lsqr(Diagonal(3), column(random_matrix(3, 1, 23), 0), atol=1e-14, btol=1e-14)
    assert_true(diag.istop >= 1)
    with assert_raises():
        _ = lsqr(DenseOperator(A), zeros[DType.float64](Shape(5)))
    with assert_raises():
        _ = lsqr(DenseOperator(A), b, damp=-1.0)


def main() raises:
    cg_contracts()
    lsqr_contracts()
    print("krylov contracts passed: CG and LSQR vs Cholesky/SVD, damping, wide, limits, custom operators, errors")
