"""Validated access to NuMojo storage; no replacement array or allocator."""
from numojo import NDArray, zeros
from std.math import isfinite


@fieldwise_init
struct NumericalError(Copyable, Movable, Writable):
    """Stable kind, operation, and zero-based index (-1 when not applicable)."""

    var kind: String
    var operation: String
    var index: Int

    @implicit
    def __init__(out self, error: Error):
        self.kind = "storage"
        self.operation = String(error)
        self.index = -1


def check_dtype[dtype: DType]():
    comptime assert (
        dtype == DType.float32 or dtype == DType.float64
    ), "expected Float32 or Float64"


def square_order[
    dtype: DType
](a: NDArray[dtype], operation: String) raises NumericalError -> Int:
    check_dtype[dtype]()
    if a.ndim != 2:
        raise NumericalError("shape", operation, -1)
    if a.shape[0] != a.shape[1]:
        raise NumericalError("shape", operation, -1)
    return a.shape[0]


def rhs_columns[
    dtype: DType
](b: NDArray[dtype], n: Int, operation: String) raises NumericalError -> Int:
    check_dtype[dtype]()
    if b.ndim != 1 and b.ndim != 2:
        raise NumericalError("shape", operation, -1)
    if b.shape[0] != n:
        raise NumericalError("shape", operation, -1)
    return b.shape[1] if b.ndim == 2 else 1


@always_inline
def entry[
    dtype: DType
](a: NDArray[dtype], i: Int, j: Int) raises NumericalError -> SIMD[dtype, 1]:
    return a.unsafe_get(i * Int(a.strides[0]) + j * Int(a.strides[1]))


def check_triangle[
    dtype: DType
](
    a: NDArray[dtype], lower: Bool, unit: Bool, operation: String
) raises NumericalError:
    var n = square_order(a, operation)
    for i in range(n):
        for j in range(i + 1):
            if unit and i == j:
                continue
            var x = entry(a, i, j) if lower else entry(a, j, i)
            if not isfinite(x):
                raise NumericalError("nonfinite_input", operation, i)


def compact_copy[
    dtype: DType
](a: NDArray[dtype]) raises NumericalError -> NDArray[dtype]:
    """Copy logical entries, preserving vector/matrix shape and dtype."""
    check_dtype[dtype]()
    if a.ndim != 1 and a.ndim != 2:
        raise NumericalError("shape", "compact_copy", -1)
    var cols = a.shape[1] if a.ndim == 2 else 1
    var stride = Int(a.strides[1]) if a.ndim == 2 else 0
    var row_stride = Int(a.strides[0])
    var compact = row_stride == cols and (a.ndim == 1 or stride == 1)
    if compact and a.offset == 0 and a._buf.size == a.size:
        # Measured fast path: NuMojo bulk copy, only when the backing allocation
        # is exactly the compact logical array (never a larger sliced backing).
        return a.copy()
    var result = zeros[dtype](a.shape)
    for i in range(a.shape[0]):
        for j in range(cols):
            result.unsafe_set(
                i * cols + j, a.unsafe_get(i * row_stride + j * stride)
            )
    return result^


def check_rhs_finite[
    dtype: DType
](b: NDArray[dtype], operation: String) raises NumericalError:
    var cols = b.shape[1] if b.ndim == 2 else 1
    var stride = Int(b.strides[1]) if b.ndim == 2 else 0
    var row_stride = Int(b.strides[0])
    for i in range(b.shape[0]):
        for j in range(cols):
            if not isfinite(b.unsafe_get(i * row_stride + j * stride)):
                raise NumericalError("nonfinite_input", operation, i)


def check_exclusive[
    dtype: DType
](a: NDArray[dtype], operation: String) raises NumericalError:
    # NuMojo's pinned ownership query counts managed aliases, including views.
    # External buffers are excluded because their aliases cannot be counted.
    if a.offset != 0 or not a.flags.C_CONTIGUOUS or not a.flags.WRITEABLE:
        raise NumericalError("layout", operation, -1)
    if not a.flags.OWNDATA or a._buf.ref_count() != 1:
        raise NumericalError("alias", operation, -1)
