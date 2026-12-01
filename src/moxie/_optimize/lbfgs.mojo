"""Unconstrained limited-memory BFGS with a strict strong-Wolfe line search."""
from numojo import NDArray, Shape
from std.math import abs, isfinite, max, min
from .contracts import Config, EvaluationState, Objective, Status, valid_vector
from .history import History
from .line_search import LineSearch, LineSearchConfig
from ._vectors import dot, norm_inf


struct LBFGS[dtype: DType](Movable):
    var state: EvaluationState[Self.dtype]
    var history: History[Self.dtype]
    var line_search: LineSearch[Self.dtype]
    var direction: NDArray[Self.dtype]
    var history_updates: Int
    var skipped_updates: Int
    var direction_resets: Int

    def __init__(
        out self,
        n: Int,
        var config: Config = Config(),
        var line_search: LineSearchConfig = LineSearchConfig(),
    ) raises:
        self.state = EvaluationState[Self.dtype](n, config.copy())
        self.history = History[Self.dtype](n, config.history_size)
        self.line_search = LineSearch[Self.dtype](n, line_search^)
        self.direction = NDArray[Self.dtype](Shape(n))
        self.history_updates = 0
        self.skipped_updates = 0
        self.direction_resets = 0

    def initialize[
        O: Objective
    ](
        mut self,
        mut objective: O,
        initial: NDArray[Self.dtype],
        cancelled: Bool = False,
    ) -> Bool:
        self.history.clear()
        self.history_updates = 0
        self.skipped_updates = 0
        self.direction_resets = 0
        self.line_search.last_step = 0
        self.line_search.trials = 0
        if not self.state.initialize(objective, initial, cancelled):
            return False
        if (
            norm_inf(self.state.gradient)
            <= self.state.config.gradient_tolerance
        ):
            self.state.status = Status.converged_gradient
        return True

    def step[
        O: Objective
    ](mut self, mut objective: O, cancelled: Bool = False) -> Bool:
        """Return whether a step was accepted; inspect state.status for termination.
        """
        if self.state.status != Status.ready:
            return False
        if not self.state.has_accepted:
            self.state.status = Status.invalid_state
            return False
        if cancelled:
            self.state.reject_trial()
            self.state.status = Status.cancelled
            return False
        if self.state.iterations >= self.state.config.max_iterations:
            self.state.status = Status.iteration_limit
            return False
        self.history.direction(self.state.gradient, self.direction)
        var slope = dot(self.state.gradient, self.direction)
        if (
            not valid_vector(self.direction, self.state.x.size)
            or not isfinite(slope)
            or slope >= 0
        ):
            self.history.clear()
            self.history.direction(self.state.gradient, self.direction)
            self.direction_resets += 1
        var initial_step = Float64(1)
        if self.state.iterations == 0:
            initial_step = min(Float64(1), 1 / norm_inf(self.state.gradient))
        if not self.line_search.search(
            self.state, objective, self.direction, initial_step
        ):
            return False
        var old_value = Float64(self.state.value)
        if self.history.update(
            self.state.x,
            self.state._trial_x,
            self.state.gradient,
            self.state._trial_gradient,
        ):
            self.history_updates += 1
        else:
            self.skipped_updates += 1
        if not self.state.accept_trial():
            return False
        if (
            norm_inf(self.state.gradient)
            <= self.state.config.gradient_tolerance
        ):
            self.state.status = Status.converged_gradient
        elif self.state.config.function_tolerance > 0:
            var scale = max(
                Float64(1), max(abs(old_value), abs(Float64(self.state.value)))
            )
            if (
                old_value - Float64(self.state.value)
            ) / scale <= self.state.config.function_tolerance:
                self.state.status = Status.converged_function
        return True

    def minimize[
        O: Objective
    ](
        mut self,
        mut objective: O,
        initial: NDArray[Self.dtype],
        cancelled: Bool = False,
    ) -> Int:
        if self.initialize(objective, initial, cancelled):
            while self.state.status == Status.ready:
                if not self.step(objective):
                    break
        return self.state.status
