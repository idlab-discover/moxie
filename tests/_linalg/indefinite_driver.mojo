from std.sys import argv
from numojo import Shape, zeros
from moxie._linalg import symmetric_indefinite


def run[dtype: DType](text: String) raises:
    var fields = text.strip().split(" ")
    var n = Int(String(fields[1]))
    var cols = Int(String(fields[2]))
    var lower = String(fields[3]) == "1"
    var a = zeros[dtype](Shape(n,n))
    var b = zeros[dtype](Shape(n,cols))
    for i in range(n*n):
        a.unsafe_set(i, SIMD[dtype,1](Float64(String(fields[4+i]))))
    for i in range(n*cols):
        b.unsafe_set(i, SIMD[dtype,1](Float64(String(fields[4+n*n+i]))))
    var f = symmetric_indefinite(a,lower=lower)
    if f.is_singular():
        print(1)
        return
    var x = f.solve(b)
    var l = f.lower_factor()
    var d = f.diagonal_factor()
    var p = f.permutation()
    var blocks = f.blocks()
    print(0)
    for i in range(x.size):
        print(Float64(x.unsafe_get(i)))
    for i in range(l.size):
        print(Float64(l.unsafe_get(i)))
    for i in range(d.size):
        print(Float64(d.unsafe_get(i)))
    for i in range(n):
        print(p[i])
    for i in range(n):
        print(blocks[i])


def main() raises:
    var args = argv()
    var text: String
    with open(args[1], "r") as f:
        text = f.read()
    if text.startswith("32 "):
        run[DType.float32](text)
    else:
        run[DType.float64](text)
