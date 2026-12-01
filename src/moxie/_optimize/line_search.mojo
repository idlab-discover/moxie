"""Strong-Wolfe bracketing/zoom with bisection and explicit failure."""
from numojo import NDArray, Shape
from std.math import abs, isfinite, min
from .contracts import EvaluationState, Objective, Status, valid_vector
from ._vectors import dot


struct LineSearchConfig(Copyable, Movable):
    var c1: Float64
    var c2: Float64
    var min_step: Float64
    var max_step: Float64
    var max_trials: Int

    def __init__(
        out self,
        c1: Float64 = 1e-4,
        c2: Float64 = 0.9,
        min_step: Float64 = 1e-20,
        max_step: Float64 = 1e20,
        max_trials: Int = 60,
    ):
        self.c1 = c1
        self.c2 = c2
        self.min_step = min_step
        self.max_step = max_step
        self.max_trials = max_trials

    def valid(self) -> Bool:
        return (
            isfinite(self.c1)
            and isfinite(self.c2)
            and self.c1 > 0
            and self.c1 < self.c2
            and self.c2 < 1
            and isfinite(self.min_step)
            and isfinite(self.max_step)
            and self.min_step > 0
            and self.min_step < self.max_step
            and self.max_trials > 0
        )


struct LineSearch[dtype: DType](Movable):
    var candidate: NDArray[Self.dtype]
    var config: LineSearchConfig
    var last_step: Float64
    var trials: Int
    var initial_slope: Float64
    var final_slope: Float64

    def __init__(
        out self, n: Int, var config: LineSearchConfig = LineSearchConfig()
    ) raises:
        if n <= 0 or not config.valid():
            raise Error("invalid line-search configuration")
        self.candidate = NDArray[Self.dtype](Shape(n))
        self.config = config^
        self.last_step = 0
        self.trials = 0
        self.initial_slope = 0
        self.final_slope = 0

    def search[
        O: Objective
    ](
        mut self,
        mut state: EvaluationState[Self.dtype],
        mut objective: O,
        direction: NDArray[Self.dtype],
        initial_step: Float64 = 1,
    ) -> Bool:
        """Leave a Wolfe-valid pending trial on success; never commit a step."""
        self.last_step = 0
        self.trials = 0
        self.initial_slope = 0
        self.final_slope = 0
        state.reject_trial()
        if not state.has_accepted or state.status != Status.ready:
            if state.status == Status.ready:
                state.status = Status.invalid_state
            return False
        if (
            not valid_vector(direction, state.x.size)
            or direction.strides._buf.ptr[] != 1
            or self.candidate.size != state.x.size
            or not isfinite(initial_step)
            or initial_step <= 0
        ):
            state.status = Status.invalid_input
            return False
        self.initial_slope = dot(state.gradient, direction)
        if not isfinite(self.initial_slope) or self.initial_slope >= 0:
            state.status = Status.non_descent
            return False
        var f0 = Float64(state.value)
        var lo = Float64(0)
        var flo = f0
        var hi = Float64(0)
        var bracketed = False
        var step = min(initial_step, self.config.max_step)
        for attempt in range(self.config.max_trials):
            self.trials = attempt + 1
            if step < self.config.min_step or not isfinite(step):
                break
            var changed = False
            for i in range(state.x.size):
                var old = state.x.unsafe_ptr()[unsafe_offset=i]
                var value = SIMD[Self.dtype, 1](
                    Float64(old)
                    + step * Float64(direction.unsafe_ptr()[unsafe_offset=i])
                )
                self.candidate.unsafe_ptr()[unsafe_offset=i] = value
                changed = changed or value != old
            if not changed:
                # An unbracketed tiny direction may need a larger representable step.
                if not bracketed and step < self.config.max_step:
                    step = min(step * 2, self.config.max_step)
                    continue
                break
            var finite_trial = valid_vector(self.candidate, state.x.size)
            if finite_trial:
                finite_trial = state.evaluate_trial(objective, self.candidate)
                if not finite_trial:
                    if state.status != Status.nonfinite:
                        return False
                    state.reject_trial()
            var value = Float64(0)
            var slope = Float64(0)
            if finite_trial:
                value = Float64(state._trial_value)
                slope = dot(state._trial_gradient, direction)
                finite_trial = isfinite(slope)
            if (
                not finite_trial
                or value - f0 > self.config.c1 * step * self.initial_slope
                or (lo > 0 and value >= flo)
            ):
                hi = step
                bracketed = True
            else:
                if abs(slope) <= -self.config.c2 * self.initial_slope:
                    self.last_step = step
                    self.final_slope = slope
                    return True
                if (bracketed and slope * (hi - lo) >= 0) or (
                    not bracketed and slope >= 0
                ):
                    hi = lo
                    bracketed = True
                lo = step
                flo = value
            state.reject_trial()
            var next_step = min(step * 2, self.config.max_step)
            if bracketed:
                next_step = lo + (hi - lo) * 0.5
            if next_step == step or (
                bracketed and (next_step == lo or next_step == hi)
            ):
                break
            step = next_step
        state.reject_trial()
        state.status = Status.line_search_failed
        return False
