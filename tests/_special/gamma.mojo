"""Gamma-family scalar kernels against SciPy 1.18.1 reference values.

References were produced with `scipy.special.digamma/gammaln/betaln`
(SciPy 1.18.1, NumPy 2.5, linux-64); see docs/validation.md.
"""
from moxie._special import digamma, gammaln, betaln
from std.math import abs, isnan, isinf, max
from std.testing import assert_true


def close(actual: Float64, expected: Float64, rtol: Float64, atol: Float64) -> Bool:
    return abs(actual - expected) <= atol + rtol * abs(expected)


def check_table() raises:
    var xs: List[Float64] = [
        1e-300, 1e-8, 0.1, 0.5, 1.0, 1.4616321449683622, 1.5, 2.0, 3.7,
        9.99, 10.0, 10.5, 55.3, 1000.0, 1e8, 1e15, -0.5, -1.5, -2.25, -10.1,
    ]
    var psi: List[Float64] = [
        -9.999999999999999e299, -100000000.57721564, -10.423754940411076,
        -1.9635100260214235, -0.5772156649015329, -9.241265521729427e-17,
        0.03648997397857652, 0.42278433509846713, 1.1671535393615113,
        2.250700372831201, 2.251752589066721, 2.3030010342976865,
        4.003704067974628, 6.907255195648812, 18.420680738952367,
        34.538776394910684, 0.03648997397857651, 0.7031566406452434,
        4.158583564657972, 12.03005224854831,
    ]
    var lg: List[Float64] = [
        690.7755278982137, 18.42068073818021, 2.252712651734206,
        0.5723649429247, 0.0, -0.1214862905358497, -0.12078223763524526,
        0.0, 1.428072326665388, 12.779315214350195, 12.801827480081469,
        13.940625219403763, 165.5204008360175, 5905.220423209181,
        1742068066.1038349, 3.3538776394910668e16, 1.2655121234846454,
        0.860047015376481, 0.5555015450206474, -13.020973271011497,
    ]
    for i in range(len(xs)):
        # Relative 1e-14 plus 1e-15 absolute near the roots of psi.
        var d = digamma(xs[i])
        assert_true(close(d, psi[i], 1e-14, 1e-15), String("digamma(", xs[i], ") = ", d, " expected ", psi[i]))
        var g = gammaln(xs[i])
        assert_true(close(g, lg[i], 1e-14, 1e-15), String("gammaln(", xs[i], ") = ", g, " expected ", lg[i]))
    var a: List[Float64] = [0.5, 1.0, 3.5, 1000.0, 0.001, 250.0]
    var b: List[Float64] = [0.5, 2.0, 100.25, 2000.0, 5.0, 0.01]
    var beta: List[Float64] = [
        1.1447298858494, -0.6931471805599453, -14.969072931648398,
        -1911.8746142144482, 6.905672657062074, 4.544285081798989,
    ]
    for i in range(len(a)):
        var v = betaln(a[i], b[i])
        # Absolute accuracy scales with the log-gamma magnitudes combined.
        var scale = max(abs(gammaln(a[i] + b[i])), 1.0)
        assert_true(close(v, beta[i], 1e-13, 4e-16 * scale), String("betaln = ", v, " expected ", beta[i]))
        assert_true(close(betaln(b[i], a[i]), v, 0.0, 0.0), "betaln must be symmetric")


def check_special_values() raises:
    assert_true(isinf(digamma(0.0)) and digamma(0.0) < 0, "psi(+0) = -inf")
    assert_true(isinf(digamma(-0.0)) and digamma(-0.0) > 0, "psi(-0) = +inf")
    assert_true(isnan(digamma(-2.0)), "psi at negative integer is NaN")
    var infinity = Float64(1e308) * 10.0
    assert_true(isinf(digamma(infinity)) and digamma(infinity) > 0, "psi(inf) = inf")
    assert_true(isnan(digamma(-infinity)), "psi(-inf) is NaN")
    var not_a_number = infinity - infinity
    assert_true(isnan(digamma(not_a_number)), "NaN propagates")
    assert_true(isinf(gammaln(0.0)) and isinf(gammaln(-3.0)), "gammaln poles")
    assert_true(isnan(betaln(not_a_number, 1.0)), "betaln NaN")
    # Recurrence identity psi(x + 1) = psi(x) + 1/x across the series switch.
    var x = 0.25
    while x < 30.0:
        assert_true(close(digamma(x + 1.0), digamma(x) + 1.0 / x, 4e-15, 4e-15), String("recurrence at ", x))
        x += 0.37


def main() raises:
    check_table()
    check_special_values()
    print("PASS digamma, gammaln and betaln against SciPy 1.18.1 references")
