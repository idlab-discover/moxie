"""Read `op a x` lines from a file and print one native result per line."""
from std.sys import argv
from moxie._special import gammainc, gammaincc, gammaincinv, gammainccinv


def main() raises:
    var text = open(String(argv()[1]), "r").read()
    for line in text.splitlines():
        var fields = line.split(" ")
        if len(fields) != 3:
            continue
        var op = String(fields[0])
        var a = Float64(String(fields[1]))
        var x = Float64(String(fields[2]))
        var value: Float64
        if op == "gammainc":
            value = gammainc(a, x)
        elif op == "gammaincc":
            value = gammaincc(a, x)
        elif op == "gammaincinv":
            value = gammaincinv(a, x)
        else:
            value = gammainccinv(a, x)
        print(value)
