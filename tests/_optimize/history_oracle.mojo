from moxie._optimize.history import History
from numojo import NDArray, Shape
from std.testing import assert_true


def check[dtype: DType]() raises:
    var old = NDArray[dtype](Shape(3))
    var s = NDArray[dtype](Shape(3))
    var y = NDArray[dtype](Shape(3))
    var g = NDArray[dtype](Shape(3))
    var result = NDArray[dtype](Shape(3))
    for i in range(3):
        old.unsafe_ptr()[unsafe_offset=i] = 0
        g.unsafe_ptr()[unsafe_offset=i] = SIMD[dtype, 1](i + 1)
    var history = History[dtype](3, 2)
    for pair in range(4):
        var a = SIMD[dtype, 1](1)
        var b = SIMD[dtype, 1](2)
        var c = SIMD[dtype, 1](-1)
        if pair == 1:
            a = 0.5
            b = -1
            c = 2
        elif pair == 2:
            a = -1
            b = 1
            c = 1
        elif pair == 3:
            a = 1
            b = -1
            c = 0
        s.unsafe_ptr()[unsafe_offset=0] = a
        s.unsafe_ptr()[unsafe_offset=1] = b
        s.unsafe_ptr()[unsafe_offset=2] = c
        y.unsafe_ptr()[unsafe_offset=0] = 4 * a + b
        y.unsafe_ptr()[unsafe_offset=1] = a + 3 * b + c
        y.unsafe_ptr()[unsafe_offset=2] = b + 2 * c
        assert_true(history.update(old, s, old, y))
        history.direction(g, result)
        print(
            String(dtype),
            pair,
            result.unsafe_ptr()[unsafe_offset=0],
            result.unsafe_ptr()[unsafe_offset=1],
            result.unsafe_ptr()[unsafe_offset=2],
            sep=",",
        )


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
