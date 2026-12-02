from std.sys import argv
from numojo import Shape, zeros
from moxie._linalg import cholesky, symmetric_slogdet


def run[dtype: DType](text: String, spd: Bool) raises:
    var fields = text.strip().split(" ")
    var n = Int(String(fields[1]))
    var lower = String(fields[2]) == "1"
    var a = zeros[dtype](Shape(n,n))
    for i in range(n*n):
        a.unsafe_set(i, SIMD[dtype,1](Float64(String(fields[3+i]))))
    if spd:
        var result = cholesky(a,lower=lower).slogdet()
        print(0,result.sign,result.logabsdet)
    else:
        var result = symmetric_slogdet(a,lower=lower)
        print(0,result.sign,result.logabsdet)


def main() raises:
    var args = argv()
    var text: String
    with open(args[1], "r") as f:
        text = f.read()
    if text.startswith("32 "):
        run[DType.float32](text,args[2]=="spd")
    else:
        run[DType.float64](text,args[2]=="spd")
