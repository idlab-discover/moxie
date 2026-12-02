"""Native contracts for bessel_kv / bessel_kv_scaled."""
from moxie._linalg import NumericalError
from moxie._special import bessel_kv, bessel_kv_scaled
from std.math import abs, isinf, sqrt
from std.sys import llvm_intrinsic
from std.testing import assert_equal, assert_true
from std.utils.numerics import inf, nan

comptime PI = 3.14159265358979323846


def _exp(x: Float64) -> Float64:
    return llvm_intrinsic["llvm.exp", Float64, has_side_effect=False](x)


def close(got: Float64, expected: Float64, rtol: Float64) raises:
    assert_true(
        abs(got - expected) <= rtol * abs(expected),
        String("got ", got, " expected ", expected),
    )


def expect_kind(nu: Float64, x: Float64, kind: String) raises:
    try:
        _ = bessel_kv(nu, x)
    except e:
        assert_equal(e.kind, kind)
        assert_equal(e.operation, "bessel_kv")
        return
    raise Error("expected NumericalError " + kind)


def main() raises:
    var xs: List[Float64] = [1e-8, 0.01, 0.5, 1.0, 1.9, 2.0, 2.1, 5.0, 30.0, 300.0]
    for x in xs:
        var half = sqrt(PI / (2.0 * x)) * _exp(-x)
        close(bessel_kv(0.5, x), half, 4e-15)
        close(bessel_kv(-0.5, x), half, 4e-15)
        close(bessel_kv(1.5, x), half * (1.0 + 1.0 / x), 4e-15)
        close(bessel_kv(2.5, x), half * (1.0 + 3.0 / x + 3.0 / (x * x)), 4e-15)
        close(bessel_kv_scaled(0.5, x), sqrt(PI / (2.0 * x)), 4e-15)
        for nu in [0.0, 0.3, 1.0, 3.7, 12.25]:
            close(bessel_kv(-nu, x), bessel_kv(nu, x), 1e-15)
            # K_{nu+1} = K_{nu-1} + (2 nu / x) K_nu
            var lhs = bessel_kv(nu + 1.0, x)
            var rhs = bessel_kv(nu - 1.0, x) + (2.0 * nu / x) * bessel_kv(nu, x)
            close(lhs, rhs, 1e-13)
            close(bessel_kv_scaled(nu, x), bessel_kv(nu, x) * _exp(x), 1e-13)
    print("PASS half-integer closed forms, order symmetry, recurrence and scaling")
    assert_true(isinf(bessel_kv(0.0, 0.0)) and bessel_kv(0.0, 0.0) > 0)
    assert_true(isinf(bessel_kv_scaled(2.5, 0.0)))
    assert_equal(bessel_kv(1.0, inf[DType.float64]()), 0.0)
    assert_true(isinf(bessel_kv(400.0, 1e-3)))  # overflow like SciPy
    assert_equal(bessel_kv(0.0, 800.0), 0.0)  # underflow like SciPy
    assert_true(bessel_kv_scaled(0.0, 800.0) > 0)
    expect_kind(1.0, -1.0, "domain")
    expect_kind(nan[DType.float64](), 1.0, "nonfinite_input")
    expect_kind(1.0, nan[DType.float64](), "nonfinite_input")
    print("PASS zero, infinite, overflow/underflow and invalid-input contracts")
