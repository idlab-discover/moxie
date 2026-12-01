"""Scalar, input-dtype triangular substitution over NuMojo arrays."""
from numojo import NDArray
from std.math import isfinite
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


def _preflight[
    dtype: DType
](
    a: NDArray[dtype], b: NDArray[dtype], lower: Bool, unit: Bool
) raises NumericalError:
    var n = square_order(a, "triangular_solve")
    _ = rhs_columns(b, n, "triangular_solve")
    check_triangle(a, lower, unit, "triangular_solve")
    check_rhs_finite(b, "triangular_solve")
    if not unit:
        for i in range(n):
            if entry(a, i, i) == 0:
                raise NumericalError("singular", "triangular_solve", i)


def _substitute[
    dtype: DType
](
    a: NDArray[dtype],
    mut b: NDArray[dtype],
    lower: Bool,
    transpose: Bool,
    unit: Bool,
) raises NumericalError:
    # Internal: validated A and compact B; no allocation or factor copy.
    var n = a.shape[0]
    var cols = b.shape[1] if b.ndim == 2 else 1
    var forward = lower != transpose
    var row_stride = Int(a.strides[1]) if transpose else Int(a.strides[0])
    var col_stride = Int(a.strides[0]) if transpose else Int(a.strides[1])
    for step in range(n):
        var i = step if forward else n - 1 - step
        for col in range(cols):
            var value = b.unsafe_get(i * cols + col)
            for solved in range(step):
                var j = solved if forward else n - 1 - solved
                var coefficient = a.unsafe_get(i * row_stride + j * col_stride)
                value -= coefficient * b.unsafe_get(j * cols + col)
            if not unit:
                value /= a.unsafe_get(i * (row_stride + col_stride))
            if not isfinite(value):
                raise NumericalError("nonfinite_output", "triangular_solve", i)
            b.unsafe_set(i * cols + col, value)


def triangular_solve[
    dtype: DType
](
    a: NDArray[dtype],
    b: NDArray[dtype],
    *,
    lower: Bool = True,
    transpose: Bool = False,
    unit_diagonal: Bool = False,
) raises NumericalError -> NDArray[dtype]:
    """Solve op(T) X = B; return an independent array with B's shape/dtype."""
    _preflight(a, b, lower, unit_diagonal)
    var result = compact_copy(b)
    _substitute(a, result, lower, transpose, unit_diagonal)
    return result^


def triangular_solve_inplace[
    dtype: DType
](
    a: NDArray[dtype],
    mut b: NDArray[dtype],
    *,
    lower: Bool = True,
    transpose: Bool = False,
    unit_diagonal: Bool = False,
) raises NumericalError:
    """Overwrite exclusive compact B. Numerical failure may leave partial output.
    """
    _preflight(a, b, lower, unit_diagonal)
    check_exclusive(b, "triangular_solve_inplace")
    if a.size != 0 and b.size != 0 and a._buf.ptr == b._buf.ptr:
        raise NumericalError("alias", "triangular_solve_inplace", -1)
    _substitute(a, b, lower, transpose, unit_diagonal)
