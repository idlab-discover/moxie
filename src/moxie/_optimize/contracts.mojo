"""Objective evaluation and accepted-state boundary; no optimization algorithm."""
from std.math import nan
from numojo import NDArray, Shape
from std.math import isfinite


struct Status:
    comptime ready = 0
    comptime converged_gradient = 1
    comptime converged_function = 2
    comptime iteration_limit = 3
    comptime evaluation_limit = 4
    comptime cancelled = 5
    comptime invalid_input = 6
    comptime nonfinite = 7
    comptime callback_error = 8
    comptime line_search_failed = 9
    comptime invalid_state = 10
    comptime non_descent = 11


struct Config(Copyable, Movable):
    var max_iterations: Int
    var max_evaluations: Int
    var history_size: Int
    var gradient_tolerance: Float64
    var function_tolerance: Float64

    def __init__(
        out self,
        max_iterations: Int = 1000,
        max_evaluations: Int = 15000,
        history_size: Int = 10,
        gradient_tolerance: Float64 = 1e-5,
        function_tolerance: Float64 = 0.0,
    ):
        self.max_iterations = max_iterations
        self.max_evaluations = max_evaluations
        self.history_size = history_size
        self.gradient_tolerance = gradient_tolerance
        self.function_tolerance = function_tolerance

    def valid(self) -> Bool:
        return (
            self.max_iterations >= 0
            and self.max_evaluations >= 0
            and self.history_size > 0
            and isfinite(self.gradient_tolerance)
            and self.gradient_tolerance >= 0
            and isfinite(self.function_tolerance)
            and self.function_tolerance >= 0
        )


trait Objective:
    comptime dtype: DType

    def evaluate(
        mut self, x: NDArray[Self.dtype], mut gradient: NDArray[Self.dtype]
    ) raises -> SIMD[Self.dtype, 1]:
        ...


def valid_vector[dtype: DType](x: NDArray[dtype], n: Int) -> Bool:
    if x.ndim != 1 or x.size != n:
        return False
    var ptr = x.unsafe_ptr()
    for i in range(n):
        if not isfinite(ptr[unsafe_offset=i * x.strides._buf.ptr[]]):
            return False
    return True


def copy_vector[dtype: DType](x: NDArray[dtype], mut dest: NDArray[dtype]):
    # Internal only: caller validates lengths and metadata before entry.
    var source = x.unsafe_ptr()
    var target = dest.unsafe_ptr()
    for i in range(x.size):
        target[unsafe_offset=i] = source[unsafe_offset=i * x.strides._buf.ptr[]]


struct EvaluationState[dtype: DType](Movable):
    """Own four disjoint NDArray buffers; commit only explicitly accepted trials.
    """

    var x: NDArray[Self.dtype]
    var gradient: NDArray[Self.dtype]
    var _trial_x: NDArray[Self.dtype]
    var _trial_gradient: NDArray[Self.dtype]
    var value: SIMD[Self.dtype, 1]
    var _trial_value: SIMD[Self.dtype, 1]
    var config: Config
    var has_accepted: Bool
    var _trial_ready: Bool
    var evaluations: Int
    var iterations: Int
    var status: Int
    var error_message: String

    def __init__(out self, n: Int, var config: Config = Config()) raises:
        comptime assert (
            Self.dtype == DType.float32 or Self.dtype == DType.float64
        )
        if n <= 0 or not config.valid():
            raise Error("positive dimension and valid configuration required")
        self.x = NDArray[Self.dtype](Shape(n))
        self.gradient = NDArray[Self.dtype](Shape(n))
        self._trial_x = NDArray[Self.dtype](Shape(n))
        self._trial_gradient = NDArray[Self.dtype](Shape(n))
        self.value = 0
        self._trial_value = 0
        self.config = config^
        self.has_accepted = False
        self._trial_ready = False
        self.evaluations = 0
        self.iterations = 0
        self.status = Status.ready
        self.error_message = ""
        for i in range(n):
            self.x.unsafe_ptr()[unsafe_offset=i] = 0
            self.gradient.unsafe_ptr()[unsafe_offset=i] = 0

    def initialize[
        O: Objective
    ](
        mut self,
        mut objective: O,
        initial: NDArray[Self.dtype],
        cancelled: Bool = False,
    ) -> Bool:
        """Reset counts and validity; evaluate initial state without an iteration.
        """
        self.has_accepted = False
        self._trial_ready = False
        self.evaluations = 0
        self.iterations = 0
        self.status = Status.ready
        self.error_message = ""
        if not self._evaluate(objective, initial, cancelled):
            return False
        self._commit()
        return True

    def evaluate_trial[
        O: Objective
    ](
        mut self,
        mut objective: O,
        candidate: NDArray[Self.dtype],
        cancelled: Bool = False,
    ) -> Bool:
        self._trial_ready = False
        if not self.has_accepted or self.status != Status.ready:
            if self.status == Status.ready:
                self.status = Status.invalid_state
            return False
        if cancelled:
            self.status = Status.cancelled
            return False
        if self.iterations >= self.config.max_iterations:
            self.status = Status.iteration_limit
            return False
        return self._evaluate(objective, candidate, False)

    def _evaluate[
        O: Objective
    ](
        mut self,
        mut objective: O,
        candidate: NDArray[Self.dtype],
        cancelled: Bool,
    ) -> Bool:
        comptime assert O.dtype == Self.dtype
        if cancelled:
            self.status = Status.cancelled
            return False
        if not valid_vector(candidate, self.x.size):
            self.status = Status.invalid_input
            return False
        if self.evaluations >= self.config.max_evaluations:
            self.status = Status.evaluation_limit
            return False
        copy_vector(candidate, self._trial_x)
        for i in range(self.x.size):
            self._trial_gradient.unsafe_ptr()[unsafe_offset=i] = nan[
                Self.dtype
            ]()
        self.evaluations += 1
        try:
            self._trial_value = objective.evaluate(
                rebind[NDArray[O.dtype]](self._trial_x),
                rebind[NDArray[O.dtype]](self._trial_gradient),
            ).cast[Self.dtype]()
        except err:
            self.error_message = String(err)
            self.status = Status.callback_error
            return False
        if not isfinite(self._trial_value) or not valid_vector(
            self._trial_gradient, self.x.size
        ):
            self.status = Status.nonfinite
            return False
        self._trial_ready = True
        return True

    def accept_trial(mut self, cancelled: Bool = False) -> Bool:
        if cancelled:
            self._trial_ready = False
            self.status = Status.cancelled
            return False
        if not self._trial_ready or self.status != Status.ready:
            self._trial_ready = False
            if self.status == Status.ready:
                self.status = Status.invalid_state
            return False
        self._commit()
        self.iterations += 1
        return True

    def reject_trial(mut self):
        self._trial_ready = False
        # A line search may shrink a nonfinite trial and try again.
        if self.has_accepted and self.status == Status.nonfinite:
            self.status = Status.ready

    def function_evaluations(self) -> Int:
        return self.evaluations

    def gradient_evaluations(self) -> Int:
        return self.evaluations

    def _commit(mut self):
        copy_vector(self._trial_x, self.x)
        copy_vector(self._trial_gradient, self.gradient)
        self.value = self._trial_value
        self.has_accepted = True
        self._trial_ready = False
