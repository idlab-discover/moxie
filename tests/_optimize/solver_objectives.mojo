"""Analytic test objectives with optional machine-readable evaluation traces."""
from moxie._optimize import Objective
from numojo import NDArray


struct SolverObjective[dtype_: DType](Objective):
    comptime dtype = Self.dtype_
    var kind: Int
    var fixture_id: Int
    var trace: Bool
    var calls: Int

    def __init__(out self, kind: Int, fixture_id: Int = 0, trace: Bool = False):
        self.kind = kind
        self.fixture_id = fixture_id
        self.trace = trace
        self.calls = 0

    def evaluate(
        mut self, x: NDArray[Self.dtype], mut gradient: NDArray[Self.dtype]
    ) raises -> SIMD[Self.dtype, 1]:
        if x.size != 2:
            raise Error("two-dimensional fixture required")
        var a = x.unsafe_ptr()[unsafe_offset=0]
        var b = x.unsafe_ptr()[unsafe_offset=1]
        var g0 = SIMD[Self.dtype, 1](0)
        var g1 = SIMD[Self.dtype, 1](0)
        var value = SIMD[Self.dtype, 1](0)
        if self.kind == 0:
            g0 = a - 1
            g1 = 2 * (b - 2)
            value = 0.5 * (a - 1) * (a - 1) + (b - 2) * (b - 2)
        elif self.kind == 1:
            var residual = b - a * a
            g0 = -400 * a * residual + 2 * (a - 1)
            g1 = 200 * residual
            value = 100 * residual * residual + (1 - a) * (1 - a)
        elif self.kind == 2:
            g0 = a
            g1 = 10000 * b
            value = 0.5 * (a * a + 10000 * b * b)
        elif self.kind == 3:
            var da = a - 1
            var db = b + 2
            g0 = 4 * da + db
            g1 = da + 3 * db
            value = 0.5 * (4 * da * da + 2 * da * db + 3 * db * db)
        else:
            raise Error("unknown fixture")
        gradient.unsafe_ptr()[unsafe_offset=0] = g0
        gradient.unsafe_ptr()[unsafe_offset=1] = g1
        self.calls += 1
        if self.trace:
            print(
                self.fixture_id,
                String(Self.dtype),
                "evaluation",
                self.calls,
                -1,
                a,
                b,
                value,
                g0,
                g1,
                0,
                0,
                0,
                -1,
                sep=",",
            )
        return value
