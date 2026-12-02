"""Analytic fixtures shared by native tests and isolated consumers."""
from std.math import nan, inf
from moxie._optimize import Objective
from numojo import NDArray


struct Quadratic[dtype_: DType](Objective):
    comptime dtype = Self.dtype_
    var calls: Int
    var mode: Int

    def __init__(out self):
        self.calls = 0
        self.mode = 0

    def evaluate(
        mut self, x: NDArray[Self.dtype], mut gradient: NDArray[Self.dtype]
    ) raises -> SIMD[Self.dtype, 1]:
        self.calls += 1
        if self.mode == 1:
            raise Error("fixture callback failure")
        if self.mode == 4:
            return 1  # Deliberately leave gradient unwritten.
        var value = SIMD[Self.dtype, 1](0)
        for i in range(x.size):
            var delta = x.unsafe_ptr()[unsafe_offset=i] - SIMD[Self.dtype, 1](
                i + 1
            )
            gradient.unsafe_ptr()[unsafe_offset=i] = (
                SIMD[Self.dtype, 1](i + 1) * delta
            )
            value += (
                SIMD[Self.dtype, 1](0.5)
                * SIMD[Self.dtype, 1](i + 1)
                * delta
                * delta
            )
        if self.mode == 2:
            return nan[Self.dtype]()
        if self.mode == 3:
            gradient.unsafe_ptr()[unsafe_offset=0] = inf[Self.dtype]()
        return value


struct Rosenbrock[dtype_: DType](Objective):
    comptime dtype = Self.dtype_

    def __init__(out self):
        pass

    def evaluate(
        mut self, x: NDArray[Self.dtype], mut gradient: NDArray[Self.dtype]
    ) raises -> SIMD[Self.dtype, 1]:
        if x.size != 2:
            raise Error("Rosenbrock fixture requires two coordinates")
        var a = x.unsafe_ptr()[unsafe_offset=0]
        var b = x.unsafe_ptr()[unsafe_offset=1]
        var residual = b - a * a
        gradient.unsafe_ptr()[unsafe_offset=0] = -400 * a * residual + 2 * (
            a - 1
        )
        gradient.unsafe_ptr()[unsafe_offset=1] = 200 * residual
        return 100 * residual * residual + (1 - a) * (1 - a)
