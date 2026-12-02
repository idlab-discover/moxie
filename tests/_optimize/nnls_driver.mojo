"""Parity driver: read the shared problem file, print status, rnorm, x per problem."""
from moxie._optimize import nnls
from numojo import NDArray, Shape, zeros
from std.sys import argv


def run[dtype: DType](tokens: List[String]) raises:
    var position = 0
    var count = Int(atof(tokens[position]))
    position += 1
    for _ in range(count):
        var m = Int(atof(tokens[position]))
        var n = Int(atof(tokens[position + 1]))
        position += 2
        var A = zeros[dtype](Shape(m, n))
        for i in range(m * n):
            A.unsafe_set(i, atof(tokens[position + i]).cast[dtype]())
        position += m * n
        var b = zeros[dtype](Shape(m))
        for i in range(m):
            b.unsafe_set(i, atof(tokens[position + i]).cast[dtype]())
        position += m
        var result = nnls(A, b)
        var line = String(String(dtype), " ", result.status, " ", result.iterations, " ", String(result.rnorm))
        for j in range(n):
            line += " " + String(Float64(result.x.unsafe_get(j)))
        print(line)


def main() raises:
    var text = open(argv()[1], "r").read()
    var tokens = List[String]()
    for token in text.split():
        tokens.append(String(token))
    run[DType.float64](tokens)
    run[DType.float32](tokens)
