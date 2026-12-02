"""Persisted L-BFGS-B fixture objectives (same formulas as the reference drivers).

Kinds: 0 quadratic 0.5 x'Ax - b'x; 1 chained Rosenbrock; 2 quadratic that returns
+inf with a zero gradient when x[0] > cap; 3 0.5|x|^2 with a negated gradient.
Accumulation order matches tools/reference/lbfgsb_driver.cpp and the Python oracle.
"""
from std.math import inf
from moxie._optimize import Objective
from numojo import NDArray


struct FixtureObjective[dtype_: DType](Objective):
    comptime dtype = Self.dtype_
    var kind: Int
    var n: Int
    var a: List[Float64]
    var b: List[Float64]
    var cap: Float64
    var calls: Int
    var trace: Bool
    var raise_at: Int

    def __init__(
        out self,
        kind: Int,
        n: Int,
        var a: List[Float64],
        var b: List[Float64],
        cap: Float64 = 0,
        trace: Bool = False,
        raise_at: Int = -1,
    ):
        self.kind = kind
        self.n = n
        self.a = a^
        self.b = b^
        self.cap = cap
        self.calls = 0
        self.trace = trace
        self.raise_at = raise_at

    def value_and_gradient(
        self, x: List[Float64], mut g: List[Float64]
    ) -> Float64:
        var n = self.n
        var f = Float64(0)
        if self.kind == 1:
            for i in range(n):
                g[i] = 0
            for i in range(n - 1):
                var r = x[i + 1] - x[i] * x[i]
                var s = 1.0 - x[i]
                f = f + (100.0 * r * r + s * s)
                g[i] = g[i] + (-400.0 * x[i] * r - 2.0 * s)
                g[i + 1] = g[i + 1] + 200.0 * r
            return f
        if self.kind == 3:
            for i in range(n):
                f = f + 0.5 * x[i] * x[i]
                g[i] = -x[i]
            return f
        if self.kind == 2 and x[0] > self.cap:
            for i in range(n):
                g[i] = 0
            return inf[DType.float64]()
        for i in range(n):
            var ax = Float64(0)
            for j in range(n):
                ax = ax + self.a[i * n + j] * x[j]
            g[i] = ax - self.b[i]
            f = f + x[i] * (0.5 * ax - self.b[i])
        return f

    def evaluate(
        mut self, x: NDArray[Self.dtype], mut gradient: NDArray[Self.dtype]
    ) raises -> SIMD[Self.dtype, 1]:
        self.calls += 1
        if self.calls == self.raise_at:
            raise Error("fixture callback failure at call ", self.calls)
        var xs = List[Float64](length=self.n, fill=0.0)
        var gs = List[Float64](length=self.n, fill=0.0)
        for i in range(self.n):
            xs[i] = Float64(x.unsafe_ptr()[unsafe_offset=i])
        var f = self.value_and_gradient(xs, gs)
        for i in range(self.n):
            gradient.unsafe_ptr()[unsafe_offset=i] = gs[i].cast[Self.dtype]()
        if self.trace:
            var line = String("evaluation,") + String(self.calls) + "," + String(f)
            for i in range(self.n):
                line += "," + String(xs[i])
            print(line)
        return f.cast[Self.dtype]()
