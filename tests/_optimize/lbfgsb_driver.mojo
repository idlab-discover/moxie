"""Native L-BFGS-B trace driver: same argv protocol as tools/reference/lbfgsb_driver.cpp.

argv: kind n m maxiter maxfun maxls gtol ftol propagate cap x0[n] lower[n] upper[n] A[n*n] b[n]
Prints `evaluation,count,f,x...` rows and one `final,...` row.
"""
from std.sys import argv
from std.math import inf
from moxie._optimize import LBFGSB, LBFGSBConfig
from numojo import NDArray, Shape
from bounded_objectives import FixtureObjective


def number(text: String) raises -> Float64:
    if text == "inf":
        return inf[DType.float64]()
    if text == "-inf":
        return -inf[DType.float64]()
    return atof(text)


def main() raises:
    var args = argv()
    var kind = Int(atol(String(args[1])))
    var n = Int(atol(String(args[2])))
    var config = LBFGSBConfig(
        history_size=Int(atol(String(args[3]))),
        max_iterations=Int(atol(String(args[4]))),
        max_evaluations=Int(atol(String(args[5]))),
        max_line_search_steps=Int(atol(String(args[6]))),
        projected_gradient_tolerance=number(String(args[7])),
        function_tolerance=number(String(args[8])),
        propagate_nonfinite=atol(String(args[9])) != 0,
    )
    var cap = number(String(args[10]))
    var position = 11
    var x0 = NDArray[DType.float64](Shape(n))
    var lower = NDArray[DType.float64](Shape(n))
    var upper = NDArray[DType.float64](Shape(n))
    for i in range(n):
        x0.unsafe_ptr()[unsafe_offset=i] = number(String(args[position + i]))
        lower.unsafe_ptr()[unsafe_offset=i] = number(String(args[position + n + i]))
        upper.unsafe_ptr()[unsafe_offset=i] = number(String(args[position + 2 * n + i]))
    position += 3 * n
    var a = List[Float64](length=n * n, fill=0.0)
    var b = List[Float64](length=n, fill=0.0)
    for i in range(n * n):
        a[i] = number(String(args[position + i]))
    position += n * n
    for i in range(n):
        b[i] = number(String(args[position + i]))
    var objective = FixtureObjective[DType.float64](kind, n, a^, b^, cap, trace=True)
    var solver = LBFGSB[DType.float64](n, config^)
    var status = solver.minimize(objective, x0, lower, upper)
    var line = String("final,") + String(status) + "," + String(solver.state.task_message)
    line += "," + String(solver.state.iterations) + "," + String(solver.state.evaluations)
    line += "," + String(Float64(solver.state.value))
    for i in range(n):
        line += "," + String(Float64(solver.state.x.unsafe_ptr()[unsafe_offset=i]))
    for i in range(n):
        line += "," + String(Float64(solver.state.gradient.unsafe_ptr()[unsafe_offset=i]))
    line += "," + String(solver.scipy_result_value)
    print(line)
    print("message," + solver.message())
    print(
        "diagnostics,restarts=", solver.restarts, ",updates=", solver.bfgs_updates,
        ",skipped=", solver.skipped_updates, ",segments=", solver.cauchy_segments,
        sep="",
    )
