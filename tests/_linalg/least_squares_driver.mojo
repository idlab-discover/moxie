from std.sys import argv
from numojo import Shape, zeros
from moxie._linalg import least_squares


def run[dtype: DType](text: String) raises:
    var fields = text.strip().split(" ")
    var m = Int(String(fields[1]))
    var n = Int(String(fields[2]))
    var cols = Int(String(fields[3]))
    var tol = Float64(String(fields[4]))
    var a = zeros[dtype](Shape(m,n))
    var b = zeros[dtype](Shape(m,cols))
    for i in range(m*n):
        a.unsafe_set(i, SIMD[dtype,1](Float64(String(fields[5+i]))))
    for i in range(m*cols):
        b.unsafe_set(i, SIMD[dtype,1](Float64(String(fields[5+m*n+i]))))
    var result = least_squares(a,b,rtol=tol,atol=0)
    print(0, result.rank)
    for i in range(result.solution.size):
        print(Float64(result.solution.unsafe_get(i)))


def main() raises:
    var args = argv()
    var text: String
    with open(args[1], "r") as f:
        text = f.read()
    if text.startswith("32 "):
        run[DType.float32](text)
    else:
        run[DType.float64](text)
