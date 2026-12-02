from moxie._optimize import Config, EvaluationState, Status
from numojo import NDArray, Shape, Item
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from objectives import Quadratic
from std.math import nan, inf


def check[dtype: DType]() raises:
    var initial = NDArray[dtype](Shape(2))
    initial[Item(0)] = 3
    initial[Item(1)] = 4
    var objective = Quadratic[dtype]()
    var state = EvaluationState[dtype](2)
    assert_true(state.initialize(objective, initial))
    assert_equal(state.evaluations, 1)
    assert_equal(state.iterations, 0)
    assert_equal(state.value, SIMD[dtype, 1](6))
    initial[Item(0)] = 1
    initial[Item(1)] = 2
    assert_true(state.evaluate_trial(objective, initial))
    assert_equal(state.value, SIMD[dtype, 1](6))
    assert_true(state.accept_trial())
    assert_equal(state.value, SIMD[dtype, 1](0))
    assert_equal(state.iterations, 1)
    objective.mode = 1
    assert_false(state.evaluate_trial(objective, initial))
    assert_equal(state.status, Status.callback_error)
    assert_equal(state.value, SIMD[dtype, 1](0))
    assert_equal(state.evaluations, 3)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    edge_cases[DType.float32]()
    edge_cases[DType.float64]()
    recovery[DType.float32]()
    recovery[DType.float64]()
    print(
        "contract tests passed: both dtypes, state isolation, budgets, failure,"
        " cancellation"
    )


def edge_cases[dtype: DType]() raises:
    var x = NDArray[dtype](Shape(2))
    x[Item(0)] = 3
    x[Item(1)] = 4
    var objective = Quadratic[dtype]()
    var zero = EvaluationState[dtype](2, Config(max_evaluations=0))
    assert_false(zero.initialize(objective, x))
    assert_equal(zero.status, Status.evaluation_limit)
    assert_equal(objective.calls, 0)
    assert_false(zero.has_accepted)
    var state = EvaluationState[dtype](2, Config(max_iterations=0))
    assert_true(state.initialize(objective, x))
    assert_false(state.evaluate_trial(objective, x))
    assert_equal(state.status, Status.iteration_limit)
    assert_equal(state.evaluations, 1)
    var one = EvaluationState[dtype](2, Config(max_evaluations=1))
    assert_true(one.initialize(objective, x))
    assert_false(one.evaluate_trial(objective, x))
    assert_equal(one.status, Status.evaluation_limit)
    assert_true(one.has_accepted)
    assert_equal(one.value, SIMD[dtype, 1](6))
    for mode in range(1, 5):
        var safe = EvaluationState[dtype](2)
        objective.mode = 0
        assert_true(safe.initialize(objective, x))
        objective.mode = mode
        assert_false(safe.evaluate_trial(objective, x))
        assert_equal(safe.evaluations, 2)
        assert_equal(safe.value, SIMD[dtype, 1](6))
        assert_false(safe.accept_trial())
        assert_equal(safe.iterations, 0)
        assert_equal(
            safe.status,
            Status.callback_error if mode == 1 else Status.nonfinite,
        )
    objective.mode = 0
    var reused = EvaluationState[dtype](2)
    assert_false(reused.initialize(objective, x, cancelled=True))
    assert_equal(reused.evaluations, 0)
    assert_equal(reused.status, Status.cancelled)
    assert_true(reused.initialize(objective, x))
    var accepted_ptr = Int(reused.x.unsafe_ptr())
    assert_true(reused.evaluate_trial(objective, x))
    reused.reject_trial()
    assert_false(reused.accept_trial())
    assert_equal(reused.status, Status.invalid_state)
    assert_true(reused.initialize(objective, x))
    assert_true(reused.evaluate_trial(objective, x))
    assert_false(reused.accept_trial(cancelled=True))
    assert_equal(reused.value, SIMD[dtype, 1](6))
    assert_equal(reused.iterations, 0)
    assert_true(reused.initialize(objective, x))
    assert_equal(Int(reused.x.unsafe_ptr()), accepted_ptr)
    var other = EvaluationState[dtype](2)
    x[Item(0)] = 1
    assert_true(other.initialize(objective, x))
    assert_equal(reused.x[Item(0)], SIMD[dtype, 1](3))
    var invalid = NDArray[dtype](Shape(1, 2))
    assert_false(reused.evaluate_trial(objective, invalid))
    assert_equal(reused.status, Status.invalid_input)
    assert_equal(reused.evaluations, 1)
    var empty = NDArray[dtype](Shape(0))
    assert_false(reused.initialize(objective, empty))
    assert_false(reused.has_accepted)
    with assert_raises():
        var bad = EvaluationState[dtype](0)
    with assert_raises():
        var bad = EvaluationState[dtype](2, Config(history_size=0))
    with assert_raises():
        var bad = EvaluationState[dtype](2, Config(max_evaluations=-1))


def recovery[dtype: DType]() raises:
    var x = NDArray[dtype](Shape(2))
    x[Item(0)] = 3
    x[Item(1)] = 4
    var state = EvaluationState[dtype](2)
    var objective = Quadratic[dtype]()
    assert_true(state.initialize(objective, x))
    objective.mode = 2
    assert_false(state.evaluate_trial(objective, x))
    state.reject_trial()
    assert_equal(state.status, Status.ready)
    objective.mode = 0
    assert_true(state.evaluate_trial(objective, x))
    assert_true(state.accept_trial())
    assert_equal(state.function_evaluations(), 3)
    assert_equal(state.gradient_evaluations(), 3)
    x[Item(0)] = nan[dtype]()
    assert_false(state.evaluate_trial(objective, x))
    assert_equal(state.status, Status.invalid_input)
    assert_equal(state.evaluations, 3)
    assert_true(state.has_accepted)
    x[Item(0)] = inf[dtype]()
    assert_false(state.initialize(objective, x))
    assert_equal(state.evaluations, 0)
    with assert_raises():
        var bad = EvaluationState[dtype](
            2, Config(gradient_tolerance=nan[DType.float64]())
        )
