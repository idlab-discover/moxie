"""Minimal source-compatibility probe; both supported storage dtypes."""
from numojo import NDArray, Shape, zeros
from std.testing import assert_equal


def probe[dtype: DType]() raises:
    var array: NDArray[dtype] = zeros[dtype](Shape(1, 1))
    array.unsafe_set(0, 2)
    assert_equal(array.unsafe_get(0), SIMD[dtype, 1](2))


def main() raises:
    probe[DType.float32]()
    probe[DType.float64]()
