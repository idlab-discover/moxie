"""Regularized incomplete gamma functions and their inverses (Float64 scalars).

P(a, x) = gamma(a, x) / Gamma(a) and Q(a, x) = 1 - P(a, x), named as in
`scipy.special` (`gammainc`, `gammaincc`, `gammaincinv`, `gammainccinv`).
The series (DLMF 8.11.4) is used for x < a + 1 and the Legendre continued
fraction (DLMF 8.9.2, modified Lentz evaluation) otherwise; the complementary
value is obtained by subtraction only when it is not the small tail.
Inverses use Halley iterations on the non-small tail, started from the
Wilson-Hilferty approximation (a > 1) or the small-shape power law (a <= 1).
Chi-squared quantities follow from chi2.cdf(x, k) = P(k/2, x/2).
"""
from std.math import abs, isfinite, isnan, lgamma, sqrt
from ._math import exp, log
from ._storage import NumericalError

comptime _EPSILON: Float64 = 2.220446049250313e-16
comptime _MAX_TERMS = 100000
comptime _TINY: Float64 = 1e-300


def _check_arguments(a: Float64, x: Float64, operation: String) raises NumericalError:
    if isnan(a) or isnan(x) or not isfinite(a) or a <= 0 or x < 0:
        raise NumericalError("domain", operation, -1)


def _log_prefactor(a: Float64, x: Float64) -> Float64:
    """Logarithm of x^a e^-x / Gamma(a)."""
    return a * log(x) - x - lgamma(a)


def _lower_series(a: Float64, x: Float64) raises NumericalError -> Float64:
    """P(a, x) by the power series; converges fastest for x < a + 1."""
    var term = 1.0 / a
    var total = term
    var denominator = a
    for _ in range(_MAX_TERMS):
        denominator += 1.0
        term *= x / denominator
        total += term
        if abs(term) <= abs(total) * _EPSILON:
            return total * exp(_log_prefactor(a, x))
    raise NumericalError("nonconvergence", "gammainc_series", _MAX_TERMS)


def _upper_fraction(a: Float64, x: Float64) raises NumericalError -> Float64:
    """Q(a, x) by the continued fraction; converges fastest for x >= a + 1."""
    var b = x + 1.0 - a
    var c = 1.0 / _TINY
    var d = 1.0 / b if b != 0 else 1.0 / _TINY
    var fraction = d
    for i in range(1, _MAX_TERMS):
        var an = -Float64(i) * (Float64(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < _TINY:
            d = _TINY
        c = b + an / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        var delta = d * c
        fraction *= delta
        if abs(delta - 1.0) <= _EPSILON:
            return fraction * exp(_log_prefactor(a, x))
    raise NumericalError("nonconvergence", "gammaincc_fraction", _MAX_TERMS)


def gammainc(a: Float64, x: Float64) raises NumericalError -> Float64:
    """Regularized lower incomplete gamma P(a, x) for a > 0 and x >= 0.

    Raises NumericalError kind `domain` for nonfinite/nonpositive `a`, NaN or
    negative `x`; `x = +inf` returns 1.
    """
    _check_arguments(a, x, "gammainc")
    if x == 0:
        return 0.0
    if not isfinite(x):
        return 1.0
    if x < a + 1.0:
        return _lower_series(a, x)
    return 1.0 - _upper_fraction(a, x)


def gammaincc(a: Float64, x: Float64) raises NumericalError -> Float64:
    """Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x)."""
    _check_arguments(a, x, "gammaincc")
    if x == 0:
        return 1.0
    if not isfinite(x):
        return 0.0
    if x < a + 1.0:
        return 1.0 - _lower_series(a, x)
    return _upper_fraction(a, x)


def _initial_guess(a: Float64, p: Float64, q: Float64) -> Float64:
    """Starting point for P(a, x) = p (equivalently Q(a, x) = q)."""
    if a > 1.0:
        # Wilson-Hilferty with a rational normal-quantile approximation.
        var tail = p if p < 0.5 else q
        var t = sqrt(-2.0 * log(tail))
        var z = (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t
        if p >= 0.5:
            z = -z
        var cube = 1.0 - 1.0 / (9.0 * a) - z / (3.0 * sqrt(a))
        return max(1e-3, a * cube * cube * cube)
    var threshold = 1.0 - a * (0.253 + a * 0.12)
    if p < threshold:
        return exp(log(p / threshold) / a)
    return 1.0 - log(q / (1.0 - threshold)) if q < 1.0 - threshold else 1.0


def _invert(a: Float64, p: Float64, q: Float64, operation: String) raises NumericalError -> Float64:
    """Halley iteration solving the smaller-tail equation for accuracy."""
    var use_lower = p <= 0.5
    var x = _initial_guess(a, p, q)
    var log_gamma = lgamma(a)
    for _ in range(200):
        if x <= 0:
            x = _TINY
        var error: Float64
        if use_lower:
            error = gammainc(a, x) - p
        else:
            error = q - gammaincc(a, x)
        # Density of the gamma distribution, the derivative of P in x.
        var density = exp((a - 1.0) * log(x) - x - log_gamma)
        if density == 0:
            break
        var ratio = error / density
        var step = ratio / (1.0 - 0.5 * min(1.0, ratio * ((a - 1.0) / x - 1.0)))
        var updated = x - step
        if updated <= 0:
            updated = 0.5 * x
        if abs(updated - x) <= 4.0 * _EPSILON * updated:
            return updated
        x = updated
    if not isfinite(x):
        raise NumericalError("nonfinite_output", operation, -1)
    return x


def gammaincinv(a: Float64, p: Float64) raises NumericalError -> Float64:
    """Inverse of P(a, x) in x: returns x with gammainc(a, x) = p, p in [0, 1]."""
    if isnan(p) or p < 0 or p > 1:
        raise NumericalError("domain", "gammaincinv", -1)
    _check_arguments(a, 0.0, "gammaincinv")
    if p == 0:
        return 0.0
    if p == 1:
        return Float64.MAX * 2.0
    return _invert(a, p, 1.0 - p, "gammaincinv")


def gammainccinv(a: Float64, q: Float64) raises NumericalError -> Float64:
    """Inverse of Q(a, x) in x: returns x with gammaincc(a, x) = q, q in [0, 1]."""
    if isnan(q) or q < 0 or q > 1:
        raise NumericalError("domain", "gammainccinv", -1)
    _check_arguments(a, 0.0, "gammainccinv")
    if q == 1:
        return 0.0
    if q == 0:
        return Float64.MAX * 2.0
    return _invert(a, 1.0 - q, q, "gammainccinv")
