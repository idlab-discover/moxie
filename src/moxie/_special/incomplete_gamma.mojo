"""Regularized incomplete gamma functions and their inverses (CPU scalars).

P(a, x) = gamma(a, x) / Gamma(a) and Q(a, x) = 1 - P(a, x), named as in
`scipy.special` (`gammainc`, `gammaincc`, `gammaincinv`, `gammainccinv`).
One evaluation serves both tails: the compensated power series (DLMF 8.7.1)
for x <= a or x - a < 1, otherwise the Legendre continued fraction (modified
Lentz). Each branch forms its small tail directly and the other with `expm1`.
Inverses use Halley iterations on the smaller tail, started from the
Wilson-Hilferty approximation (a > 1) or the small-shape power law (a <= 1).
Chi-squared quantities follow from chi2.cdf(x, k) = P(k/2, x/2).

The P kernel came from Moxie's former `shared/special`; the Q and inverse
routines from mojo-linalg `feat/covariance-incomplete-gamma` (be27952).
Comparison with SciPy that chose this P: `docs/utils/special.md`.
"""
from std.math import abs, expm1, isfinite, isnan, lgamma, log, sqrt
from moxie._linalg._math import exp
from moxie._linalg._storage import NumericalError

comptime _EPSILON: Float64 = 2.220446049250313e-16
comptime _TINY: Float64 = 1e-300
comptime _MAX_TERMS = 100000


def _log1pmx(t: Float64) -> Float64:
    # log(1+t)-t without cancellation near x=a. The alternating power
    # series converges geometrically for |t| <= 1/2.
    var power = -t * t
    var total = power / 2
    for n in range(3, 80):
        power *= -t
        var term = power / Float64(n)
        total += term
        if abs(term) <= 1e-17 * abs(total):
            break
    return total


def _log_prefactor(a: Float64, x: Float64) -> Float64:
    # log(x**a * exp(-x) / Gamma(a)). Stirling's correction avoids
    # subtracting two O(a log(a)) numbers near the gamma distribution's mode.
    if a < 16:
        return a * log(x) - x - lgamma(a)
    var t = (x - a) / a
    var deviance: Float64
    if abs(t) <= 0.5:
        deviance = a * _log1pmx(t)
    else:
        var ratio = x / a
        var log_ratio = log(ratio) if ratio > 0 and isfinite(ratio) else log(x) - log(a)
        deviance = a * log_ratio + (a - x)
    var inv = 1 / a
    var inv2 = inv * inv
    var correction = inv * (1.0 / 12 + inv2 * (-1.0 / 360 + inv2 * (
        1.0 / 1260 + inv2 * (-1.0 / 1680 + inv2 * (1.0 / 1188
        - inv2 * 691.0 / 360360)))))
    return deviance + 0.5 * log(a) - 0.91893853320467274178 - correction


def _check_arguments(a: Float64, x: Float64, operation: String) raises NumericalError:
    if not isfinite(a) or a <= 0 or isnan(x) or x < 0:
        raise NumericalError("domain", operation, -1)


def _probability(value: Float64, operation: String) raises NumericalError -> Float64:
    if not isfinite(value) or value < -4e-14 or value > 1 + 4e-14:
        raise NumericalError("nonfinite_output", operation, -1)
    return min(Float64(1), max(Float64(0), value))


def _tail(a: Float64, x: Float64, upper: Bool, operation: String) raises NumericalError -> Float64:
    """P(a, x), or Q(a, x) when `upper`, for validated a > 0 and finite x > 0.

    Raises NumericalError kind `nonconvergence` after 100000 terms rather than
    returning a truncated approximation.
    """
    if a == 1:
        return exp(-x) if upper else -expm1(-x)

    var log_factor = _log_prefactor(a, x)
    # Far tails: the gamma Chernoff bound is exp(a*log(x/a)+a-x).
    # These thresholds are below half a subnormal / half an ulp at one.
    if a >= 16:
        var bound_log = log_factor - 0.5 * log(a) + 0.91893853320467274178
        # Dropping the positive Stirling correction makes this an estimate;
        # the margins (746 vs 745.14, 40 vs 37.43) exceed that correction.
        if x < a and bound_log < -746:
            return 1.0 if upper else 0.0
        # Q itself is small but representable here: only P rounds to one.
        if x > a and bound_log < -40 and not upper:
            return 1.0

    # Subtract instead of adding one to a: for large a, a+1 rounds to a.
    if x <= a or x - a < 1:
        # DLMF 8.7.1, normalized to begin at 1 (not 1/a).
        var term = Float64(1)
        var total = Float64(1)
        var compensation = Float64(0)
        for n in range(1, _MAX_TERMS + 1):
            term *= x / (a + Float64(n))
            var corrected = term - compensation
            var next_total = total + corrected
            compensation = (next_total - total) - corrected
            total = next_total
            var ratio = x / (a + Float64(n + 1))
            # Bound the entire positive remainder by a geometric tail.
            if term * ratio <= 2e-16 * total * (1 - ratio):
                var scale = log_factor - log(a)
                if a < 16:
                    scale = a * log(x) - x - lgamma(a + 1)
                var log_p = scale + log(total)
                return _probability(-expm1(log_p) if upper else exp(log_p), operation)
    else:
        # Upper gamma continued fraction, evaluated by modified Lentz.
        # b_n=x+1-a+2n, numerator n*(a-n). This branch has b_0>=2.
        var b = (x - a) + 1
        var c = Float64(1e300)
        var d = 1 / b
        var h = d
        for n in range(1, _MAX_TERMS + 1):
            var an = Float64(n) * (a - Float64(n))
            b += 2
            d = b + an * d
            c = b + an / c
            if abs(d) < _TINY:
                d = _TINY
            if abs(c) < _TINY:
                c = _TINY
            d = 1 / d
            var delta = c * d
            h *= delta
            if abs(delta - 1) <= 4e-16:
                var log_q = log_factor + log(h)
                return _probability(exp(log_q) if upper else -expm1(log_q), operation)
            if not isfinite(h):
                raise NumericalError("nonfinite_output", operation, -1)
    raise NumericalError("nonconvergence", operation, _MAX_TERMS)


def gammainc(a: Float64, x: Float64) raises NumericalError -> Float64:
    """Regularized lower incomplete gamma P(a, x) for finite a > 0 and x >= 0.

    `x = +inf` returns 1. Raises NumericalError kind `domain` for nonfinite or
    nonpositive `a` and NaN or negative `x`. Scalar CPU operation; no
    allocation, random state, Python or array broadcasting.
    """
    _check_arguments(a, x, "gammainc")
    if x == 0:
        return 0.0
    if not isfinite(x):
        return 1.0
    return _tail(a, x, False, "gammainc")


def gammainc(a: Float32, x: Float32) raises NumericalError -> Float32:
    """Widen Float32 arguments, evaluate in Float64, round once on return."""
    return Float32(gammainc(Float64(a), Float64(x)))


def gammaincc(a: Float64, x: Float64) raises NumericalError -> Float64:
    """Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x); same domain."""
    _check_arguments(a, x, "gammaincc")
    if x == 0:
        return 1.0
    if not isfinite(x):
        return 0.0
    return _tail(a, x, True, "gammaincc")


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
