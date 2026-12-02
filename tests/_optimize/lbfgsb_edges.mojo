"""Native L-BFGS-B contracts: validation, statuses, failure recovery, dtypes, reuse."""
from std.math import abs, inf, nan
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie._optimize import LBFGSB, LBFGSBConfig, Status
from numojo import NDArray, Shape
from bounded_objectives import FixtureObjective


def vector[dtype: DType](values: List[Float64]) raises -> NDArray[dtype]:
    var out = NDArray[dtype](Shape(len(values)))
    for i in range(len(values)):
        out.unsafe_ptr()[unsafe_offset=i] = values[i].cast[dtype]()
    return out^


def coupled() -> List[Float64]:
    return [4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0]


def quadratic[dtype: DType](raise_at: Int = -1) -> FixtureObjective[dtype]:
    return FixtureObjective[dtype](0, 3, coupled(), [10.0, -10.0, 5.0], raise_at=raise_at)


def value_at(objective: FixtureObjective, x: NDArray) -> Float64:
    var xs = List[Float64](length=objective.n, fill=0.0)
    var gs = List[Float64](length=objective.n, fill=0.0)
    for i in range(objective.n):
        xs[i] = Float64(x.unsafe_ptr()[unsafe_offset=i])
    return objective.value_and_gradient(xs, gs)


def test_invalid_configuration() raises:
    with assert_raises():
        _ = LBFGSB[DType.float64](0)
    with assert_raises():
        _ = LBFGSB[DType.float64](2, LBFGSBConfig(history_size=0))
    with assert_raises():
        _ = LBFGSB[DType.float64](2, LBFGSBConfig(max_line_search_steps=0))
    with assert_raises():
        _ = LBFGSB[DType.float64](2, LBFGSBConfig(function_tolerance=-1.0))
    with assert_raises():
        _ = LBFGSB[DType.float64](2, LBFGSBConfig(projected_gradient_tolerance=nan[DType.float64]()))
    with assert_raises():
        _ = LBFGSB[DType.float64](2, LBFGSBConfig(max_iterations=-1))


def test_invalid_problem() raises:
    var solver = LBFGSB[DType.float64](3)
    var objective = quadratic[DType.float64]()
    var ok = vector[DType.float64]([0.0, 0.0, 0.0])
    var lo = vector[DType.float64]([-1.0, -1.0, -1.0])
    var hi = vector[DType.float64]([1.0, 1.0, 1.0])
    with assert_raises(contains="rank-1"):
        _ = solver.minimize(objective, vector[DType.float64]([0.0, 0.0]), lo, hi)
    with assert_raises(contains="lower and upper"):
        _ = solver.minimize(objective, ok, vector[DType.float64]([0.0]), hi)
    with assert_raises(contains="greater than an upper"):
        _ = solver.minimize(objective, ok, vector[DType.float64]([2.0, -1.0, -1.0]), hi)
    with assert_raises(contains="NaN"):
        _ = solver.minimize(objective, ok, vector[DType.float64]([nan[DType.float64](), -1.0, -1.0]), hi)
    with assert_raises(contains="not finite"):
        _ = solver.minimize(objective, vector[DType.float64]([inf[DType.float64](), 0.0, 0.0]), lo, hi)
    with assert_raises(contains="excludes"):
        _ = solver.minimize(objective, ok, vector[DType.float64]([inf[DType.float64](), -1.0, -1.0]), vector[DType.float64]([inf[DType.float64](), 1.0, 1.0]))
    assert_equal(objective.calls, 0)


def test_active_bounds_kkt[dtype: DType]() raises:
    var solver = LBFGSB[dtype](3)
    var objective = quadratic[dtype]()
    var lo = vector[dtype]([-1.0, -1.0, -1.0])
    var hi = vector[dtype]([1.0, 1.0, 1.0])
    var status = solver.minimize(objective, vector[dtype]([0.0, 0.0, 0.0]), lo, hi)
    assert_true(solver.converged())
    assert_equal(status, Status.converged_gradient)
    assert_equal(solver.scipy_warnflag(), 0)
    var tolerance = 1e-5 if dtype == DType.float64 else 1e-3
    for i in range(3):
        var xi = Float64(solver.state.x.unsafe_ptr()[unsafe_offset=i])
        var gi = Float64(solver.state.gradient.unsafe_ptr()[unsafe_offset=i])
        assert_true(xi >= -1.0 and xi <= 1.0)
        var projected = xi - min(1.0, max(-1.0, xi - gi))
        assert_true(abs(projected) <= tolerance)
    # Box minimizer of the coupled quadratic: every coordinate active,
    # x = (u, l, u) (the unconstrained x2 given x0, x1 would be 3).
    assert_true(abs(Float64(solver.state.x.unsafe_ptr()[unsafe_offset=0]) - 1.0) < 1e-6)
    assert_true(abs(Float64(solver.state.x.unsafe_ptr()[unsafe_offset=1]) + 1.0) < 1e-6)
    assert_true(abs(Float64(solver.state.x.unsafe_ptr()[unsafe_offset=2]) - 1.0) < 1e-6)


def test_callback_error_first_call() raises:
    var solver = LBFGSB[DType.float64](3)
    var objective = quadratic[DType.float64](raise_at=1)
    var lo = vector[DType.float64]([-1.0, -1.0, -1.0])
    var hi = vector[DType.float64]([1.0, 1.0, 1.0])
    var status = solver.minimize(objective, vector[DType.float64]([0.0, 0.0, 0.0]), lo, hi)
    assert_equal(status, Status.callback_error)
    assert_false(solver.state.has_accepted)
    assert_true("fixture callback failure" in solver.message())
    assert_equal(solver.state.evaluations, 1)


def test_callback_error_preserves_accepted_point() raises:
    var solver = LBFGSB[DType.float64](3)
    var objective = FixtureObjective[DType.float64](1, 3, List[Float64](length=9, fill=0.0), List[Float64](length=3, fill=0.0), raise_at=6)
    var lo = vector[DType.float64]([-2.0, -2.0, -2.0])
    var hi = vector[DType.float64]([2.0, 2.0, 2.0])
    var status = solver.minimize(objective, vector[DType.float64]([-1.2, 1.0, 0.5]), lo, hi)
    assert_equal(status, Status.callback_error)
    assert_true(solver.state.has_accepted)
    assert_equal(solver.state.evaluations, 6)
    assert_equal(Float64(solver.state.value), value_at(objective, solver.state.x))
    assert_equal(solver.scipy_warnflag(), 2)


def test_nonfinite_policy() raises:
    var a: List[Float64] = [1.0, 0.0, 0.0, 1.0]
    var lo = vector[DType.float64]([-inf[DType.float64](), -inf[DType.float64]()])
    var hi = vector[DType.float64]([inf[DType.float64](), inf[DType.float64]()])
    var start = vector[DType.float64]([0.0, 0.0])
    var strict = LBFGSB[DType.float64](2)
    var barrier = FixtureObjective[DType.float64](2, 2, a.copy(), [3.0, 1.0], cap=1.0)
    assert_equal(strict.minimize(barrier, start, lo, hi), Status.nonfinite)
    assert_true(strict.state.has_accepted)
    assert_equal(Float64(strict.state.value), value_at(barrier, strict.state.x))
    var scipy_like = LBFGSB[DType.float64](2, LBFGSBConfig(propagate_nonfinite=True))
    var second = FixtureObjective[DType.float64](2, 2, a^, [3.0, 1.0], cap=1.0)
    var status = scipy_like.minimize(second, start, lo, hi)
    assert_true(status != Status.nonfinite)
    assert_true(Float64(scipy_like.state.x.unsafe_ptr()[unsafe_offset=0]) <= 1.0)


def test_budgets_follow_scipy() raises:
    var n = 2
    var zeros = List[Float64](length=4, fill=0.0)
    var lo = vector[DType.float64]([-2.0, -2.0])
    var hi = vector[DType.float64]([2.0, 2.0])
    var start = vector[DType.float64]([-1.2, 1.0])
    # maxiter=0: SciPy still completes the first iteration before stopping.
    var solver = LBFGSB[DType.float64](n, LBFGSBConfig(max_iterations=0))
    var rosen = FixtureObjective[DType.float64](1, n, zeros.copy(), [0.0, 0.0])
    assert_equal(solver.minimize(rosen, start, lo, hi), Status.iteration_limit)
    assert_equal(solver.state.iterations, 1)
    assert_equal(solver.message(), "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT")
    assert_equal(solver.scipy_warnflag(), 1)
    var limited = LBFGSB[DType.float64](n, LBFGSBConfig(max_evaluations=0))
    var rosen2 = FixtureObjective[DType.float64](1, n, zeros^, [0.0, 0.0])
    assert_equal(limited.minimize(rosen2, start, lo, hi), Status.evaluation_limit)
    assert_true(limited.state.evaluations > 0)


def test_all_fixed_and_reuse() raises:
    var a: List[Float64] = [1.0, 0.0, 0.0, 1.0]
    var solver = LBFGSB[DType.float64](2)
    var objective = FixtureObjective[DType.float64](0, 2, a.copy(), [1.0, 1.0])
    var bounds = vector[DType.float64]([1.0, 2.0])
    assert_equal(solver.minimize(objective, vector[DType.float64]([5.0, -5.0]), bounds, bounds), Status.converged_gradient)
    assert_equal(solver.state.evaluations, 1)
    assert_equal(solver.state.iterations, 0)
    assert_equal(Float64(solver.state.x.unsafe_ptr()[unsafe_offset=1]), 2.0)
    assert_equal(solver.message(), "All independent variables were fixed by bounds.")
    # Reusing the workspace for another problem equals a fresh solver.
    var lo = vector[DType.float64]([-0.5, -3.0])
    var hi = vector[DType.float64]([0.5, 3.0])
    var start = vector[DType.float64]([0.0, 0.0])
    var fresh = LBFGSB[DType.float64](2)
    var first = FixtureObjective[DType.float64](0, 2, a.copy(), [1.0, 1.0])
    var second = FixtureObjective[DType.float64](0, 2, a^, [1.0, 1.0])
    _ = solver.minimize(first, start, lo, hi)
    _ = fresh.minimize(second, start, lo, hi)
    assert_equal(solver.state.iterations, fresh.state.iterations)
    assert_equal(solver.state.evaluations, fresh.state.evaluations)
    assert_false(solver.all_fixed)
    for i in range(2):
        assert_equal(solver.state.x.unsafe_ptr()[unsafe_offset=i], fresh.state.x.unsafe_ptr()[unsafe_offset=i])


def test_float32_rosenbrock() raises:
    var zeros = List[Float64](length=4, fill=0.0)
    var solver = LBFGSB[DType.float32](2, LBFGSBConfig(projected_gradient_tolerance=1e-4))
    var rosen = FixtureObjective[DType.float32](1, 2, zeros^, [0.0, 0.0])
    var lo = vector[DType.float32]([-2.0, -2.0])
    var hi = vector[DType.float32]([0.8, 2.0])
    _ = solver.minimize(rosen, vector[DType.float32]([-1.2, 1.0]), lo, hi)
    assert_true(solver.state.has_accepted)
    assert_true(abs(Float64(solver.state.x.unsafe_ptr()[unsafe_offset=0]) - 0.8) < 1e-5)
    assert_true(abs(Float64(solver.state.x.unsafe_ptr()[unsafe_offset=1]) - 0.64) < 1e-3)


def main() raises:
    test_invalid_configuration()
    test_invalid_problem()
    test_active_bounds_kkt[DType.float64]()
    test_active_bounds_kkt[DType.float32]()
    test_callback_error_first_call()
    test_callback_error_preserves_accepted_point()
    test_nonfinite_policy()
    test_budgets_follow_scipy()
    test_all_fixed_and_reuse()
    test_float32_rosenbrock()
    print("lbfgsb edges: 10 contract groups passed")
