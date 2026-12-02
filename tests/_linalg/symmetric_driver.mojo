from std.sys import argv
from numojo import Shape, zeros
from moxie._linalg import symmetric_eigh


def run[dtype: DType](text: String) raises:
    var fields = text.strip().split(" ")
    var n = Int(String(fields[1]))
    var tol = Float64(String(fields[2]))
    var lower = String(fields[3]) == "1"
    var a = zeros[dtype](Shape(n,n))
    for i in range(n*n):
        a.unsafe_set(i, SIMD[dtype,1](Float64(String(fields[4+i]))))
    var f = symmetric_eigh(a, lower=lower)
    var w = f.eigenvalues()
    var v = f.eigenvectors()
    var inv = f.pseudoinverse(rtol=tol,atol=0)
    print(0,inv.rank)
    for i in range(w.size):
        print(Float64(w.unsafe_get(i)))
    for i in range(v.size):
        print(Float64(v.unsafe_get(i)))
    for i in range(inv.matrix.size):
        print(Float64(inv.matrix.unsafe_get(i)))


def main() raises:
    var args = argv()
    var text: String
    with open(args[1], "r") as f:
        text = f.read()
    if text.startswith("32 "):
        run[DType.float32](text)
    else:
        run[DType.float64](text)
