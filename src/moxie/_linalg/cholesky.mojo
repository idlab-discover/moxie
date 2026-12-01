"""Unblocked Cholesky factors, with canonical lower-triangular storage."""
from numojo import NDArray, Shape, zeros
from std.math import sqrt, isfinite
from ._math import log
from ._determinant import SignedLogDet
from ._storage import (
    NumericalError,
    square_order,
    rhs_columns,
    entry,
    check_triangle,
    check_rhs_finite,
    check_exclusive,
    compact_copy,
)
from .triangular import _substitute


def _factorize[
    dtype: DType
](a: NDArray[dtype], lower: Bool) raises NumericalError -> NDArray[dtype]:
    var n = square_order(a, "cholesky")
    check_triangle(a, lower, False, "cholesky")
    var factor = zeros[dtype](Shape(n, n))
    # Column-oriented textbook recurrence. Input's other triangle is unread.
    for col in range(n):
        var diagonal = entry(a, col, col)
        for k in range(col):
            var previous = factor.unsafe_get(col * n + k)
            diagonal -= previous * previous
        if not isfinite(diagonal):
            raise NumericalError("nonfinite_output", "cholesky", col)
        if diagonal <= 0:
            raise NumericalError("not_positive_definite", "cholesky", col)
        var root = sqrt(diagonal)
        factor.unsafe_set(col * n + col, root)
        for row in range(col + 1, n):
            var value = entry(a, row, col) if lower else entry(a, col, row)
            for k in range(col):
                value -= factor.unsafe_get(row * n + k) * factor.unsafe_get(
                    col * n + k
                )
            value /= root
            if not isfinite(value):
                raise NumericalError("nonfinite_output", "cholesky", row)
            factor.unsafe_set(row * n + col, value)
    return factor^


struct CholeskyFactor[dtype: DType](Copyable, Movable):
    """Owned factor. Prefer cholesky(A); lower_factor() returns a deep snapshot.
    """

    var _factor: NDArray[Self.dtype]

    def __init__(
        out self, a: NDArray[Self.dtype], *, lower: Bool = True
    ) raises NumericalError:
        self._factor = _factorize(a, lower)

    def lower_factor(self) -> NDArray[Self.dtype]:
        """Independent canonical L, such that A = L L.T."""
        return self._factor.copy()

    def order(self) raises NumericalError -> Int:
        return self._factor.shape[0]

    def slogdet(self) raises NumericalError -> SignedLogDet:
        var n = self.order()
        var total: Float64 = 0
        for i in range(n):
            total += 2 * log(Float64(self._factor.unsafe_get(i * n + i)))
        return SignedLogDet(1, total)

    def solve(
        self, b: NDArray[Self.dtype]
    ) raises NumericalError -> NDArray[Self.dtype]:
        _ = rhs_columns(b, self.order(), "CholeskyFactor.solve")
        check_rhs_finite(b, "CholeskyFactor.solve")
        var result = compact_copy(b)
        _substitute(self._factor, result, True, False, False)
        _substitute(self._factor, result, True, True, False)
        return result^

    def solve_inplace(self, mut b: NDArray[Self.dtype]) raises NumericalError:
        _ = rhs_columns(b, self.order(), "CholeskyFactor.solve_inplace")
        check_rhs_finite(b, "CholeskyFactor.solve_inplace")
        check_exclusive(b, "CholeskyFactor.solve_inplace")
        if b.size != 0 and b._buf.ptr == self._factor._buf.ptr:
            raise NumericalError("alias", "CholeskyFactor.solve_inplace", -1)
        _substitute(self._factor, b, True, False, False)
        _substitute(self._factor, b, True, True, False)


def cholesky[
    dtype: DType
](
    a: NDArray[dtype], *, lower: Bool = True
) raises NumericalError -> CholeskyFactor[dtype]:
    """Factor the selected triangle without mutating or aliasing A."""
    return CholeskyFactor[dtype](a, lower=lower)
