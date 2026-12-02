from moxie._optimize import (
    Config,
    LBFGS,
    LineSearch,
    LineSearchConfig,
    EvaluationState,
    Objective,
    Status,
)
from moxie._optimize.history import History
from moxie._optimize._vectors import norm_inf, dot
from numojo import NDArray, Shape, Item
from std.testing import (
    assert_equal,
    assert_true,
    assert_false,
    assert_raises,
    assert_almost_equal,
)
from std.math import abs, nan
from objectives import Quadratic


struct EdgeObjective[dtype_: DType](Objective):
    comptime dtype = Self.dtype_
    var mode: Int
    var calls: Int

    def __init__(out self, mode: Int):
        self.mode = mode
        self.calls = 0

    def evaluate(
        mut self, x: NDArray[Self.dtype], mut gradient: NDArray[Self.dtype]
    ) raises -> SIMD[Self.dtype, 1]:
        self.calls += 1
        var value = SIMD[Self.dtype, 1](0)
        if self.mode == 4 and self.calls > 1:
            raise Error("callback failed during search")
        for i in range(x.size):
            var v = x.unsafe_ptr()[unsafe_offset=i]
            if self.mode == 0:  # Constant.
                gradient.unsafe_ptr()[unsafe_offset=i] = 0
            elif self.mode == 1:  # Linear, no stationary point.
                gradient.unsafe_ptr()[unsafe_offset=i] = 1
                value += v
            else:
                var weight = SIMD[Self.dtype, 1](1)
                if self.mode == 2 and i == 1:
                    weight = 10000
                elif self.mode == 5:
                    weight = 1e-12
                elif self.mode == 6:
                    weight = 1e12
                gradient.unsafe_ptr()[unsafe_offset=i] = weight * v
                value += 0.5 * weight * v * v
        if self.mode == 3 and x.unsafe_ptr()[unsafe_offset=0] < 0:
            return nan[Self.dtype]()
        return value


def cases[dtype: DType]() raises:
    var x = NDArray[dtype](Shape(2))
    x[Item(0)] = 3
    x[Item(1)] = 4
    var q = Quadratic[dtype]()
    var zero = LBFGS[dtype](2, Config(max_evaluations=0))
    assert_equal(zero.minimize(q, x), Status.evaluation_limit)
    assert_equal(q.calls, 0)
    assert_false(zero.state.has_accepted)
    var no_steps = LBFGS[dtype](2, Config(max_iterations=0))
    assert_equal(no_steps.minimize(q, x), Status.iteration_limit)
    assert_equal(no_steps.state.evaluations, 1)
    var one_eval = LBFGS[dtype](2, Config(max_evaluations=1))
    assert_equal(one_eval.minimize(q, x), Status.evaluation_limit)
    assert_equal(one_eval.state.value, SIMD[dtype, 1](6))
    assert_equal(one_eval.state.iterations, 0)
    var one_step = LBFGS[dtype](
        2, Config(max_iterations=1, gradient_tolerance=0)
    )
    assert_equal(one_step.minimize(q, x), Status.iteration_limit)
    assert_equal(one_step.state.iterations, 1)
    var flat = EdgeObjective[dtype](0)
    var solver = LBFGS[dtype](2)
    assert_equal(solver.minimize(flat, x), Status.converged_gradient)
    assert_equal(solver.state.iterations, 0)
    var linear = EdgeObjective[dtype](1)
    assert_equal(solver.minimize(linear, x), Status.line_search_failed)
    assert_equal(solver.state.iterations, 0)
    assert_equal(solver.state.x[Item(0)], SIMD[dtype, 1](3))
    assert_equal(solver.state.value, SIMD[dtype, 1](7))
    assert_equal(solver.state.evaluations, linear.calls)
    var callback = EdgeObjective[dtype](4)
    assert_equal(solver.minimize(callback, x), Status.callback_error)
    assert_equal(solver.state.evaluations, 2)
    assert_equal(solver.state.x[Item(0)], SIMD[dtype, 1](3))
    assert_equal(solver.minimize(q, x, cancelled=True), Status.cancelled)
    assert_equal(solver.state.evaluations, 0)
    assert_true(solver.initialize(q, x))
    assert_false(solver.step(q, cancelled=True))
    assert_equal(solver.state.status, Status.cancelled)
    assert_equal(solver.state.evaluations, 1)
    var tolerance = Float64(1e-7)
    comptime if dtype == DType.float32:
        tolerance = 1e-4
    var scaled = EdgeObjective[dtype](2)
    var conditioned = LBFGS[dtype](2, Config(gradient_tolerance=tolerance))
    assert_equal(conditioned.minimize(scaled, x), Status.converged_gradient)
    assert_true(norm_inf(conditioned.state.gradient) <= tolerance)
    var address = Int(conditioned.history.s.unsafe_ptr())
    assert_equal(conditioned.minimize(scaled, x), Status.converged_gradient)
    assert_equal(Int(conditioned.history.s.unsafe_ptr()), address)
    var tiny = EdgeObjective[dtype](5)
    var small_scale = LBFGS[dtype](2, Config(gradient_tolerance=1e-18))
    assert_equal(small_scale.minimize(tiny, x), Status.converged_gradient)
    assert_true(norm_inf(small_scale.state.gradient) <= 1e-18)
    var huge = EdgeObjective[dtype](6)
    assert_equal(conditioned.minimize(huge, x), Status.converged_gradient)
    assert_true(norm_inf(conditioned.state.gradient) <= tolerance)
    var function_stop = LBFGS[dtype](
        2, Config(gradient_tolerance=0, function_tolerance=1)
    )
    assert_equal(function_stop.minimize(q, x), Status.converged_function)
    assert_equal(function_stop.state.iterations, 1)
    var limited = LBFGS[dtype](2, Config(max_evaluations=2))
    # Rosenbrock-like overshooting direction is tested independently below.
    assert_equal(limited.minimize(scaled, x), Status.evaluation_limit)
    assert_equal(limited.state.evaluations, 2)
    with assert_raises():
        var bad = LBFGS[dtype](0)
    with assert_raises():
        var bad = LBFGS[dtype](2, Config(history_size=0))
    with assert_raises():
        var bad = LBFGS[dtype](2, line_search=LineSearchConfig(c1=0.9, c2=0.1))
    with assert_raises():
        var bad = LineSearch[dtype](2, LineSearchConfig(max_trials=0))
    with assert_raises():
        var bad = LineSearch[dtype](
            2, LineSearchConfig(max_step=nan[DType.float64]())
        )


def searches[dtype: DType]() raises:
    var x = NDArray[dtype](Shape(1))
    var direction = NDArray[dtype](Shape(1))
    x[Item(0)] = 1
    direction[Item(0)] = -1
    var objective = EdgeObjective[dtype](3)
    var state = EvaluationState[dtype](1)
    var search = LineSearch[dtype](1)
    assert_true(state.initialize(objective, x))
    # First trial x=-1 returns NaN; zoom must recover to the exact minimizer x=0.
    assert_true(search.search(state, objective, direction, initial_step=2))
    assert_equal(state.evaluations, 3)
    assert_equal(state.iterations, 0)
    assert_equal(state.value, SIMD[dtype, 1](0.5))
    assert_equal(search.last_step, Float64(1))
    assert_true(
        abs(search.final_slope) <= -search.config.c2 * search.initial_slope
    )
    assert_true(state.accept_trial())
    assert_equal(state.value, SIMD[dtype, 1](0))
    direction[Item(0)] = 1
    assert_true(state.initialize(objective, x))
    assert_false(search.search(state, objective, direction))
    assert_equal(state.status, Status.non_descent)
    assert_equal(state.evaluations, 1)
    direction[Item(0)] = 0
    assert_true(state.initialize(objective, x))
    assert_false(search.search(state, objective, direction))
    assert_equal(state.status, Status.non_descent)
    direction[Item(0)] = -1
    var short_search = LineSearch[dtype](1, LineSearchConfig(max_trials=1))
    assert_true(state.initialize(objective, x))
    assert_false(
        short_search.search(state, objective, direction, initial_step=2)
    )
    assert_equal(state.status, Status.line_search_failed)
    assert_equal(state.value, SIMD[dtype, 1](0.5))
    assert_false(state.accept_trial())
    var limited = EvaluationState[dtype](1, Config(max_evaluations=2))
    assert_true(limited.initialize(objective, x))
    assert_false(search.search(limited, objective, direction, initial_step=2))
    assert_equal(limited.status, Status.evaluation_limit)
    assert_equal(limited.evaluations, 2)
    assert_equal(limited.value, SIMD[dtype, 1](0.5))
    var capped = LineSearch[dtype](1, LineSearchConfig(max_step=0.01))
    assert_true(state.initialize(objective, x))
    assert_false(capped.search(state, objective, direction))
    assert_equal(state.status, Status.line_search_failed)
    assert_equal(state.value, SIMD[dtype, 1](0.5))
    assert_equal(state.evaluations, 2)
    # Ordinary finite overshoot exercises bracketing and zoom too.
    objective.mode = 2
    assert_true(state.initialize(objective, x))
    assert_true(search.search(state, objective, direction, initial_step=8))
    assert_true(
        Float64(state._trial_value) - Float64(state.value)
        <= search.config.c1 * search.last_step * search.initial_slope
    )
    assert_true(
        abs(search.final_slope) <= -search.config.c2 * search.initial_slope
    )


def history_checks[dtype: DType]() raises:
    var zero = NDArray[dtype](Shape(3))
    var s = NDArray[dtype](Shape(3))
    var y = NDArray[dtype](Shape(3))
    var g = NDArray[dtype](Shape(3))
    var result = NDArray[dtype](Shape(3))
    for i in range(3):
        zero[Item(i)] = 0
        g[Item(i)] = SIMD[dtype, 1](i + 1)
    var history = History[dtype](3, 2)
    history.direction(g, result)
    assert_equal(result[Item(2)], SIMD[dtype, 1](-3))
    for pair in range(3):
        for i in range(3):
            s[Item(i)] = 0
            y[Item(i)] = 0
        s[Item(pair)] = 1
        y[Item(pair)] = SIMD[dtype, 1](2 << pair)
        assert_true(history.update(zero, s, zero, y))
    assert_equal(history.count, 2)
    assert_equal(history.next_slot, 1)
    history.direction(g, result)
    assert_almost_equal(Float64(result[Item(0)]), Float64(-0.125))
    assert_almost_equal(Float64(result[Item(1)]), Float64(-0.5))
    assert_almost_equal(Float64(result[Item(2)]), Float64(-0.375))
    assert_false(history.update(zero, zero, zero, zero))
    y[Item(2)] = -1
    assert_false(history.update(zero, s, zero, y))
    # Positive but almost orthogonal curvature should be skipped.
    s[Item(2)] = 0
    s[Item(0)] = 1
    y[Item(0)] = 1e-20
    y[Item(1)] = 1
    y[Item(2)] = 0
    assert_false(history.update(zero, s, zero, y))
    assert_equal(history.count, 2)
    assert_equal(history.next_slot, 1)
    history.clear()
    assert_equal(history.count, 0)
    assert_equal(history.scale, Float64(1))


def main() raises:
    cases[DType.float32]()
    cases[DType.float64]()
    searches[DType.float32]()
    searches[DType.float64]()
    history_checks[DType.float32]()
    history_checks[DType.float64]()
    print(
        "L-BFGS edges passed: budgets, failures, Wolfe search, curvature,"
        " eviction, reuse, both dtypes"
    )
