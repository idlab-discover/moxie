from std.sys import argv
from numojo import Shape, zeros
from moxie._linalg import qr, svd


def run[dtype: DType](text: String, op: String) raises:
    var fields = text.strip().split(" ")
    var m = Int(String(fields[1]))
    var n = Int(String(fields[2]))
    var a = zeros[dtype](Shape(m, n))
    for i in range(m*n):
        a.unsafe_set(i, SIMD[dtype, 1](Float64(String(fields[3+i]))))
    if op == "svd":
        var f = svd(a)
        var u = f.u()
        var s = f.singular_values()
        var v = f.vt()
        print(0)
        for i in range(u.size):
            print(Float64(u.unsafe_get(i)))
        for i in range(s.size):
            print(Float64(s.unsafe_get(i)))
        for i in range(v.size):
            print(Float64(v.unsafe_get(i)))
    else:
        var f = qr(a)
        var q = f.q()
        var r = f.r()
        var p = f.permutation()
        print(0)
        for i in range(q.size):
            print(Float64(q.unsafe_get(i)))
        for i in range(r.size):
            print(Float64(r.unsafe_get(i)))
        for i in range(len(p)):
            print(p[i])


def main() raises:
    var args = argv()
    var text: String
    with open(args[1], "r") as f:
        text = f.read()
    if text.startswith("32 "):
        run[DType.float32](text, args[2])
    else:
        run[DType.float64](text, args[2])
