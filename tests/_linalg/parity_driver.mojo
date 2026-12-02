"""Native text interchange for source-reference comparisons; no Python FFI."""
from std.sys import argv
from numojo import Shape, zeros
from moxie._linalg import cholesky, triangular_solve


def run[
    dtype: DType
](
    text: String, operation: String, lower: Bool, transpose: Bool, unit: Bool
) raises:
    var fields = text.strip().split(" ")
    var n = Int(String(fields[1]))
    var cols = Int(String(fields[2]))
    if n < 1 or n > 1024 or cols < 1 or cols > 1024:
        raise Error("invalid driver dimensions")
    if len(fields) != 3 + n * n + n * cols:
        raise Error("invalid driver input length")
    var a = zeros[dtype](Shape(n, n))
    var b = zeros[dtype](Shape(n, cols))
    for i in range(n * n):
        a.unsafe_set(i, SIMD[dtype, 1](Float64(String(fields[3 + i]))))
    for i in range(n * cols):
        b.unsafe_set(i, SIMD[dtype, 1](Float64(String(fields[3 + n * n + i]))))
    try:
        if operation == "triangular":
            var x = triangular_solve(
                a, b, lower=lower, transpose=transpose, unit_diagonal=unit
            )
            print(0)
            for i in range(x.size):
                print(Float64(x.unsafe_get(i)))
        else:
            var f = cholesky(a, lower=lower)
            var x = f.solve(b)
            var l = f.lower_factor()
            print(0)
            for i in range(l.size):
                print(Float64(l.unsafe_get(i)))
            for i in range(x.size):
                print(Float64(x.unsafe_get(i)))
    except err:
        if err.kind == "not_positive_definite" or err.kind == "singular":
            print(err.index + 1)
        else:
            raise Error(String(err))


def main() raises:
    var args = argv()
    var data: String
    with open(args[1], "r") as source:
        data = source.read()
    if data.startswith("32 "):
        run[DType.float32](
            data, args[2], args[3] == "1", args[4] == "1", args[5] == "1"
        )
    else:
        run[DType.float64](
            data, args[2], args[3] == "1", args[4] == "1", args[5] == "1"
        )
