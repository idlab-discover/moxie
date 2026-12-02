"""Evaluate bessel_kv / bessel_kv_scaled on `nu x` lines read from a file."""
from std.sys import argv
from moxie._special import bessel_kv, bessel_kv_scaled


def main() raises:
    var args = argv()
    var text = open(String(args[1]), "r").read()
    var lines = text.split("\n")
    var out = String()
    for line in lines:
        var fields = line.split(" ")
        if len(fields) < 2:
            continue
        var nu = Float64(String(fields[0]))
        var x = Float64(String(fields[1]))
        out += String(bessel_kv(nu, x)) + " " + String(bessel_kv_scaled(nu, x)) + "\n"
    print(out, end="")
