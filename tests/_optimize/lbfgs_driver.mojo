from moxie._optimize import LBFGS, Config, Status
from numojo import NDArray, Shape
from solver_objectives import SolverObjective
from lbfgs_fixtures import fill_point, fixture_kind, fixture_count


def trace[dtype: DType](index: Int, event: String, solver: LBFGS[dtype]):
    print(
        index,
        String(dtype),
        event,
        solver.state.evaluations,
        solver.state.iterations,
        solver.state.x.unsafe_ptr()[unsafe_offset=0],
        solver.state.x.unsafe_ptr()[unsafe_offset=1],
        solver.state.value,
        solver.state.gradient.unsafe_ptr()[unsafe_offset=0],
        solver.state.gradient.unsafe_ptr()[unsafe_offset=1],
        solver.line_search.last_step,
        solver.line_search.initial_slope,
        solver.line_search.final_slope,
        solver.state.status,
        sep=",",
    )


def run[dtype: DType]() raises:
    var x = NDArray[dtype](Shape(2))
    var tolerance = Float64(1e-8)
    comptime if dtype == DType.float32:
        tolerance = 1e-4
    var solver = LBFGS[dtype](2, Config(gradient_tolerance=tolerance))
    for index in range(fixture_count):
        fill_point(index, x)
        var objective = SolverObjective[dtype](
            fixture_kind(index), index, trace=True
        )
        if solver.initialize(objective, x):
            trace(index, "initial", solver)
            while solver.state.status == Status.ready:
                if not solver.step(objective):
                    break
                trace(index, "accepted", solver)
        trace(index, "final", solver)


def main() raises:
    print(
        "fixture,dtype,event,evaluations,iterations,x0,x1,f,g0,g1,step,slope0,slope1,status"
    )
    run[DType.float32]()
    run[DType.float64]()
