"""Limited-memory inverse-BFGS application using a circular buffer of secant pairs."""
from numojo import NDArray, Shape
from std.math import isfinite, sqrt


struct History[dtype: DType](Movable):
    var n: Int
    var capacity: Int
    var count: Int
    var next_slot: Int
    var scale: Float64
    var s: NDArray[Self.dtype]
    var y: NDArray[Self.dtype]
    var ys: NDArray[DType.float64]
    var alpha: NDArray[DType.float64]

    def __init__(out self, n: Int, capacity: Int) raises:
        comptime assert (
            Self.dtype == DType.float32 or Self.dtype == DType.float64
        )
        if n <= 0 or capacity <= 0 or n > Int.MAX // capacity:
            raise Error("invalid history dimensions")
        self.n = n
        self.capacity = capacity
        self.count = 0
        self.next_slot = 0
        self.scale = 1
        self.s = NDArray[Self.dtype](Shape(n * capacity))
        self.y = NDArray[Self.dtype](Shape(n * capacity))
        self.ys = NDArray[DType.float64](Shape(capacity))
        self.alpha = NDArray[DType.float64](Shape(capacity))

    def clear(mut self):
        self.count = 0
        self.next_slot = 0
        self.scale = 1

    def update(
        mut self,
        old_x: NDArray[Self.dtype],
        new_x: NDArray[Self.dtype],
        old_g: NDArray[Self.dtype],
        new_g: NDArray[Self.dtype],
    ) -> Bool:
        # Internal contiguous, same-size arrays. Validate the pair before eviction.
        var sy = Float64(0)
        var yy = Float64(0)
        var ss = Float64(0)
        for i in range(self.n):
            var ds = (
                new_x.unsafe_ptr()[unsafe_offset=i]
                - old_x.unsafe_ptr()[unsafe_offset=i]
            )
            var dy = (
                new_g.unsafe_ptr()[unsafe_offset=i]
                - old_g.unsafe_ptr()[unsafe_offset=i]
            )
            sy += Float64(ds) * Float64(dy)
            yy += Float64(dy) * Float64(dy)
            ss += Float64(ds) * Float64(ds)
        var epsilon = Float64(2.220446049250313e-16)
        comptime if Self.dtype == DType.float32:
            epsilon = 1.1920928955078125e-7
        if (
            not isfinite(sy)
            or not isfinite(yy)
            or not isfinite(ss)
            or yy <= 0
            or ss <= 0
        ):
            return False
        if sy <= epsilon * sqrt(ss) * sqrt(yy):
            return False
        var scale = sy / yy
        if not isfinite(scale) or scale <= 0 or not isfinite(1 / sy):
            return False
        var offset = self.next_slot * self.n
        for i in range(self.n):
            self.s.unsafe_ptr()[unsafe_offset=offset + i] = (
                new_x.unsafe_ptr()[unsafe_offset=i]
                - old_x.unsafe_ptr()[unsafe_offset=i]
            )
            self.y.unsafe_ptr()[unsafe_offset=offset + i] = (
                new_g.unsafe_ptr()[unsafe_offset=i]
                - old_g.unsafe_ptr()[unsafe_offset=i]
            )
        self.ys.unsafe_ptr()[unsafe_offset=self.next_slot] = sy
        self.scale = scale
        self.next_slot = (self.next_slot + 1) % self.capacity
        if self.count < self.capacity:
            self.count += 1
        return True

    def direction(
        mut self, gradient: NDArray[Self.dtype], mut result: NDArray[Self.dtype]
    ):
        for i in range(self.n):
            result.unsafe_ptr()[unsafe_offset=i] = -gradient.unsafe_ptr()[
                unsafe_offset=i
            ]
        # Newest to oldest: q <- q - alpha*y.
        for age in range(self.count):
            var slot = (
                self.next_slot + self.capacity - 1 - age
            ) % self.capacity
            var value = Float64(0)
            for i in range(self.n):
                value += Float64(
                    self.s.unsafe_ptr()[unsafe_offset=slot * self.n + i]
                ) * Float64(result.unsafe_ptr()[unsafe_offset=i])
            value /= self.ys.unsafe_ptr()[unsafe_offset=slot]
            self.alpha.unsafe_ptr()[unsafe_offset=slot] = value
            for i in range(self.n):
                result.unsafe_ptr()[unsafe_offset=i] = SIMD[Self.dtype, 1](
                    Float64(result.unsafe_ptr()[unsafe_offset=i])
                    - value
                    * Float64(
                        self.y.unsafe_ptr()[unsafe_offset=slot * self.n + i]
                    )
                )
        for i in range(self.n):
            result.unsafe_ptr()[unsafe_offset=i] = SIMD[Self.dtype, 1](
                Float64(result.unsafe_ptr()[unsafe_offset=i]) * self.scale
            )
        # Oldest to newest: r <- r + (alpha-beta)*s.
        for age in range(self.count):
            var slot = (
                self.next_slot + self.capacity - self.count + age
            ) % self.capacity
            var beta = Float64(0)
            for i in range(self.n):
                beta += Float64(
                    self.y.unsafe_ptr()[unsafe_offset=slot * self.n + i]
                ) * Float64(result.unsafe_ptr()[unsafe_offset=i])
            beta /= self.ys.unsafe_ptr()[unsafe_offset=slot]
            var coefficient = self.alpha.unsafe_ptr()[unsafe_offset=slot] - beta
            for i in range(self.n):
                result.unsafe_ptr()[unsafe_offset=i] = SIMD[Self.dtype, 1](
                    Float64(result.unsafe_ptr()[unsafe_offset=i])
                    + coefficient
                    * Float64(
                        self.s.unsafe_ptr()[unsafe_offset=slot * self.n + i]
                    )
                )
