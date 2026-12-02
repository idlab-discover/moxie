"""Parity driver: `fft_driver file`, file = `bits op norm rows n values(re,im interleaved)`."""
from std.sys import argv
from numojo import Shape, zeros
from moxie._linalg import fft, ifft


def run[dtype: DType](fields: List[String]) raises:
    var op = fields[1]
    var norm = fields[2]
    var rows = Int(fields[3])
    var n = Int(fields[4])
    var re = zeros[dtype](Shape(rows, n))
    var im = zeros[dtype](Shape(rows, n))
    for k in range(rows * n):
        re.unsafe_set(k, Scalar[dtype](Float64(fields[5 + 2 * k])))
        im.unsafe_set(k, Scalar[dtype](Float64(fields[6 + 2 * k])))
    var y = fft(re, im, norm=norm) if op == "fft" else ifft(re, im, norm=norm)
    for k in range(rows * n):
        print(Float64(y.real.unsafe_get(k)), Float64(y.imag.unsafe_get(k)))


def main() raises:
    var fields = List[String]()
    with open(String(argv()[1]), "r") as f:
        for token in f.read().split():
            fields.append(String(token))
    if fields[0] == "32":
        run[DType.float32](fields)
    else:
        run[DType.float64](fields)
