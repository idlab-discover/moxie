from moxie._optimize import Config, LBFGS, Status
from numojo import NDArray, Shape, Item
from objectives import Quadratic, Rosenbrock
from std.testing import assert_equal, assert_true
from std.math import abs


def solve[dtype: DType]() raises:
    var x = NDArray[dtype](Shape(2))
    x[Item(0)] = 3
    x[Item(1)] = 4
    var q = Quadratic[dtype]()
    var tolerance = Float64(1e-8)
    comptime if dtype == DType.float32:
        tolerance = 2e-5
    var solver = LBFGS[dtype](2, Config(gradient_tolerance=tolerance))
    assert_equal(solver.minimize(q, x), Status.converged_gradient)
    assert_true(abs(Float64(solver.state.x[Item(0)]) - 1) < 2e-5)
    assert_true(abs(Float64(solver.state.x[Item(1)]) - 2) < 2e-5)
    print(
        "quadratic",
        String(dtype),
        solver.state.value,
        solver.state.iterations,
        solver.state.evaluations,
    )
    var r = Rosenbrock[dtype]()
    x[Item(0)] = -1.2
    x[Item(1)] = 1
    var result = solver.minimize(r, x)
    print(
        "rosenbrock",
        String(dtype),
        result,
        solver.state.value,
        solver.state.iterations,
        solver.state.evaluations,
    )
    assert_equal(result, Status.converged_gradient)
    assert_true(abs(Float64(solver.state.x[Item(0)]) - 1) < 1e-4)
    assert_true(abs(Float64(solver.state.x[Item(1)]) - 1) < 1e-4)


def main() raises:
    solve[DType.float32]()
    solve[DType.float64]()
