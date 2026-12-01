"""Scalar special functions: modified Bessel function of the second kind.

K_nu(x) for real order nu and x >= 0 uses Temme's series for x <= 2 and the
Steed/Campbell continued fraction (CF2) for x > 2, evaluated at the reduced
order mu = |nu| - round(|nu|) in [-1/2, 1/2), followed by stable forward
recurrence in the order (Temme 1975; Press et al., Numerical Recipes, bessik).
The reciprocal gamma factors of Temme's series use the Taylor series of
1/Gamma(z) (Abramowitz & Stegun 6.1.34), which stays accurate as mu -> 0.
"""
from std.math import abs, isinf, isnan, sin, sinh, sqrt
from std.sys import llvm_intrinsic
from std.utils.numerics import inf
from ._storage import NumericalError

comptime _PI = 3.14159265358979323846264338327950288
comptime _EPS = 1.0e-16
comptime _MAX_ITERATIONS = 10000
comptime _SERIES_LIMIT = 2.0
comptime _EXP_UNDERFLOW = 700.0


# Mojo 1.0 std.math.log/exp (and cosh, built on exp) use reduced-accuracy
# polynomials (about 3e-11 relative error for Float64 log); these helpers lower
# to the platform math runtime. std.math.sinh (via libm expm1), sin and sqrt
# are accurate and are used directly.
@always_inline
def _log(x: Float64) -> Float64:
    return llvm_intrinsic["llvm.log", Float64, has_side_effect=False](x)


@always_inline
def _exp(x: Float64) -> Float64:
    return llvm_intrinsic["llvm.exp", Float64, has_side_effect=False](x)


@always_inline
def _cosh(x: Float64) -> Float64:
    var e = _exp(abs(x))
    return 0.5 * (e + 1.0 / e)


def _temme_gammas(mu: Float64) -> Tuple[Float64, Float64, Float64, Float64]:
    """Return (gam1, gam2, 1/Gamma(1+mu), 1/Gamma(1-mu)) for |mu| <= 1/2.

    gam1 = (1/Gamma(1-mu) - 1/Gamma(1+mu)) / (2 mu) and
    gam2 = (1/Gamma(1-mu) + 1/Gamma(1+mu)) / 2, both without cancellation.
    """
    # 1/Gamma(1+z) = sum_{k>=1} c_k z^(k-1), c_k from A&S 6.1.34.
    var mu2 = mu * mu
    var odd = Float64(1.4e-15)
    odd = odd * mu2 + -2.06e-14
    odd = odd * mu2 + -3.6968e-12
    odd = odd * mu2 + 1.043427e-10
    odd = odd * mu2 + 5.0020075e-09
    odd = odd * mu2 + -2.056338417e-07
    odd = odd * mu2 + -1.2504934821e-06
    odd = odd * mu2 + 0.0001280502823882
    odd = odd * mu2 + -0.0011651675918591
    odd = odd * mu2 + -0.009621971527877
    odd = odd * mu2 + 0.1665386113822915
    odd = odd * mu2 + -0.6558780715202538
    odd = odd * mu2 + 1.0
    var even = Float64(1e-16)
    even = even * mu2 + -5.4e-15
    even = even * mu2 + 5.1e-13
    even = even * mu2 + 7.7823e-12
    even = even * mu2 + -1.1812746e-09
    even = even * mu2 + 6.116095e-09
    even = even * mu2 + 1.133027232e-06
    even = even * mu2 + -2.01348547807e-05
    even = even * mu2 + -0.0002152416741149
    even = even * mu2 + 0.007218943246663
    even = even * mu2 + -0.0421977345555443
    even = even * mu2 + -0.0420026350340952
    even = even * mu2 + 0.5772156649015329
    var plus = odd + mu * even
    var minus = odd - mu * even
    return (-even, odd, plus, minus)


def _reduced_pair(
    mu: Float64, x: Float64
) raises NumericalError -> Tuple[Float64, Float64]:
    """Return (K_mu(x), K_{mu+1}(x)) for |mu| <= 1/2, x > 0.

    The pair is unscaled for x <= 2 (Temme series) and exp(x)-scaled for
    x > 2 (continued fraction); callers select the scaling via x.
    """
    var mu2 = mu * mu
    if x <= _SERIES_LIMIT:
        var half = 0.5 * x
        var pimu = _PI * mu
        var fact = 1.0 if abs(pimu) < _EPS else pimu / sin(pimu)
        var d = -_log(half)
        var e = mu * d
        var fact2 = 1.0 if abs(e) < _EPS else sinh(e) / e
        var g = _temme_gammas(mu)
        var gam1 = g[0]
        var gam2 = g[1]
        var gampl = g[2]
        var gammi = g[3]
        var ff = fact * (gam1 * _cosh(e) + gam2 * fact2 * d)
        var total = ff
        var ee = _exp(e)
        var p = 0.5 * ee / gampl
        var q = 0.5 / (ee * gammi)
        var c = Float64(1)
        var dd = half * half
        var total1 = p
        var converged = False
        for i in range(1, _MAX_ITERATIONS + 1):
            var fi = Float64(i)
            ff = (fi * ff + p + q) / (fi * fi - mu2)
            c *= dd / fi
            p /= fi - mu
            q /= fi + mu
            var delta = c * ff
            total += delta
            total1 += c * (p - fi * ff)
            if abs(delta) < abs(total) * _EPS:
                converged = True
                break
        if not converged:
            raise NumericalError("nonconvergence", "bessel_kv", -1)
        return (total, total1 * (2.0 / x))
    var b = 2.0 * (1.0 + x)
    var d = 1.0 / b
    var h = d
    var delh = d
    var q1 = Float64(0)
    var q2 = Float64(1)
    var a1 = 0.25 - mu2
    var q = a1
    var c = a1
    var a = -a1
    var s = 1.0 + q * delh
    var converged = False
    for i in range(2, _MAX_ITERATIONS + 1):
        a -= Float64(2 * (i - 1))
        c = -a * c / Float64(i)
        var qnew = (q1 - b * q2) / a
        q1 = q2
        q2 = qnew
        q += c * qnew
        b += 2.0
        d = 1.0 / (b + a * d)
        delh = (b * d - 1.0) * delh
        h += delh
        var dels = q * delh
        s += dels
        if abs(dels / s) < _EPS:
            converged = True
            break
    if not converged:
        raise NumericalError("nonconvergence", "bessel_kv", -1)
    h = a1 * h
    var kmu = sqrt(_PI / (2.0 * x)) / s
    var k1 = kmu * (mu + x + 0.5 - h) / x
    return (kmu, k1)


def _check_arguments(
    nu: Float64, x: Float64, operation: String
) raises NumericalError:
    if isnan(nu) or isnan(x):
        raise NumericalError("nonfinite_input", operation, -1)
    if x < 0:
        raise NumericalError("domain", operation, -1)


def _kv_with_reduced_scaling(nu: Float64, x: Float64) raises NumericalError -> Float64:
    """K_nu(x) for x <= 2, exp(x) K_nu(x) for x > 2; finite nu, x > 0."""
    var order = abs(nu)
    var steps = Int(order + 0.5)
    var mu = order - Float64(steps)
    var pair = _reduced_pair(mu, x)
    var kmu = pair[0]
    var k1 = pair[1]
    var two_over_x = 2.0 / x
    for i in range(1, steps + 1):
        var next = (mu + Float64(i)) * two_over_x * k1 + kmu
        kmu = k1
        k1 = next
        if isinf(kmu):
            break
    return kmu


def bessel_kv_scaled(nu: Float64, x: Float64) raises NumericalError -> Float64:
    """Exponentially scaled K_nu(x) * exp(x), matching scipy.special.kve.

    Args:
        nu: Real order; K_{-nu} = K_nu. An infinite order returns +inf.
        x: Argument, x >= 0. x == 0 returns +inf; x == +inf returns 0.

    Returns:
        exp(x) K_nu(x); overflow for large |nu| / small x yields +inf.

    Raises:
        NumericalError kind `nonfinite_input` for NaN arguments, `domain` for
        x < 0, and `nonconvergence` if a series/continued fraction fails.
    """
    _check_arguments(nu, x, "bessel_kv_scaled")
    if x == 0 or isinf(nu):
        return inf[DType.float64]()
    if isinf(x):
        return 0.0
    var value = _kv_with_reduced_scaling(nu, x)
    if x <= _SERIES_LIMIT:
        return value * _exp(x)
    return value


def bessel_kv(nu: Float64, x: Float64) raises NumericalError -> Float64:
    """Modified Bessel function of the second kind K_nu(x), as scipy.special.kv.

    Args:
        nu: Real order; K_{-nu} = K_nu. An infinite order returns +inf.
        x: Argument, x >= 0. x == 0 returns +inf; x == +inf returns 0.

    Returns:
        K_nu(x). Large x underflows toward 0; large |nu| with small x
        overflows to +inf, as in SciPy.

    Raises:
        NumericalError kind `nonfinite_input` for NaN arguments, `domain` for
        x < 0 (SciPy returns NaN there), and `nonconvergence` if a series or
        continued fraction does not converge.
    """
    _check_arguments(nu, x, "bessel_kv")
    if x == 0 or isinf(nu):
        return inf[DType.float64]()
    if isinf(x):
        return 0.0
    var scaled = _kv_with_reduced_scaling(nu, x)
    if x <= _SERIES_LIMIT:
        return scaled
    if isinf(scaled):
        return scaled
    if x <= _EXP_UNDERFLOW or scaled <= 0:
        return scaled * _exp(-x)
    # exp(-x) would underflow before the product is formed.
    return _exp(_log(scaled) - x)
