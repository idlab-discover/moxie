"""Internal contiguous-vector kernels; Float64 scalar accumulation, no temporaries."""
from numojo import NDArray
from std.math import abs, max


def dot[dtype: DType](a: NDArray[dtype], b: NDArray[dtype]) -> Float64:
    var total = Float64(0)
    for i in range(a.size):
        total += Float64(a.unsafe_ptr()[unsafe_offset=i]) * Float64(
            b.unsafe_ptr()[unsafe_offset=i]
        )
    return total


def norm_inf[dtype: DType](a: NDArray[dtype]) -> Float64:
    var result = Float64(0)
    for i in range(a.size):
        result = max(result, abs(Float64(a.unsafe_ptr()[unsafe_offset=i])))
    return result
