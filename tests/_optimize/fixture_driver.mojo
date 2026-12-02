from moxie._optimize import EvaluationState
from numojo import NDArray, Shape, Item
from std.math import abs
from std.testing import assert_true
from objectives import Quadratic, Rosenbrock
from persisted_fixtures import fill_point, fixture_kind, fixture_count


def check[dtype: DType]() raises:
    var x = NDArray[dtype](Shape(2))
    var state = EvaluationState[dtype](2)
    var quadratic = Quadratic[dtype]()
    var rosenbrock = Rosenbrock[dtype]()
    for fixture_index in range(fixture_count):
        fill_point(fixture_index, x)
        if fixture_kind(fixture_index) == 0:
            assert_true(state.initialize(quadratic, x))
        else:
            assert_true(state.initialize(rosenbrock, x))
        print(
            fixture_index,
            String(dtype),
            state.value,
            state.gradient[Item(0)],
            state.gradient[Item(1)],
            sep=",",
        )
        var h = SIMD[dtype, 1](1e-5)
        var tolerance = SIMD[dtype, 1](2e-7)
        comptime if dtype == DType.float32:
            h = 0.001
            tolerance = 0.003
        var probe = EvaluationState[dtype](2)
        for i in range(2):
            var original = x[Item(i)]
            x[Item(i)] = original + h
            if fixture_kind(fixture_index) == 0:
                assert_true(probe.initialize(quadratic, x))
            else:
                assert_true(probe.initialize(rosenbrock, x))
            var plus = probe.value
            x[Item(i)] = original - h
            if fixture_kind(fixture_index) == 0:
                assert_true(probe.initialize(quadratic, x))
            else:
                assert_true(probe.initialize(rosenbrock, x))
            var minus = probe.value
            var finite_difference = (plus - minus) / (2 * h)
            var analytic = state.gradient[Item(i)]
            assert_true(
                abs(finite_difference - analytic)
                <= tolerance * (1 + abs(analytic))
            )
            x[Item(i)] = original


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
