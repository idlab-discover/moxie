"""Native contracts for the regularized incomplete gamma functions."""
from std.math import abs, isinf
from std.sys import llvm_intrinsic
from std.testing import assert_equal, assert_true, assert_raises
from moxie._linalg import NumericalError
from moxie._special import gammainc, gammaincc, gammaincinv, gammainccinv


def exp(x: Float64) -> Float64:
    """Platform libm exponential; std.math.exp is less accurate on Mojo 1.0."""
    return llvm_intrinsic["llvm.exp", Float64, has_side_effect=False](x)


def close(actual: Float64, expected: Float64, tolerance: Float64) -> Bool:
    return abs(actual - expected) <= tolerance * max(1.0, abs(expected))


def main() raises:
    # Endpoints and the exponential special case P(1, x) = 1 - exp(-x).
    assert_equal(gammainc(2.0, 0.0), 0.0)
    assert_equal(gammaincc(2.0, 0.0), 1.0)
    assert_equal(gammainc(2.0, Float64.MAX * 2.0), 1.0)
    assert_equal(gammaincc(2.0, Float64.MAX * 2.0), 0.0)
    for x in [0.01, 0.5, 1.0, 3.0, 30.0]:
        assert_true(close(gammainc(1.0, x), 1.0 - exp(-x), 4e-16))
        assert_true(close(gammaincc(1.0, x), exp(-x), 4e-15))
    # Complementarity and inverse round trips across both evaluation branches.
    for a in [0.1, 0.5, 2.0, 7.5, 60.0]:
        for x in [0.05, 0.9, 2.0, 8.0, 70.0]:
            assert_true(close(gammainc(a, x) + gammaincc(a, x), 1.0, 1e-14))
        for p in [1e-8, 0.025, 0.5, 0.975, 0.999999]:
            var x = gammaincinv(a, p)
            assert_true(close(gammainc(a, x), p, 1e-12))
            var y = gammainccinv(a, p)
            assert_true(close(gammaincc(a, y), p, 1e-12))
    assert_equal(gammaincinv(3.0, 0.0), 0.0)
    assert_true(isinf(gammaincinv(3.0, 1.0)))
    assert_equal(gammainccinv(3.0, 1.0), 0.0)
    assert_true(isinf(gammainccinv(3.0, 0.0)))
    # Domain errors are structured and raised before evaluation.
    for a in [0.0, -1.0, Float64.MAX * 2.0]:
        try:
            _ = gammainc(a, 1.0)
            assert_true(False)
        except e:
            assert_equal(e.kind, "domain")
    with assert_raises():
        _ = gammaincc(1.0, -1.0)
    with assert_raises():
        _ = gammaincinv(1.0, 1.5)
    with assert_raises():
        _ = gammainccinv(1.0, -0.5)
    print("PASS incomplete gamma contracts")
