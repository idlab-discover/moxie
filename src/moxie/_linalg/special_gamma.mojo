"""Scalar gamma-family special functions: digamma, gammaln and betaln.

These are Float64 scalar kernels for statistical consumers (variational
mixtures, topic models). `gammaln` delegates to the standard library `lgamma`;
`digamma` is implemented here because the pinned Mojo standard library has no
psi function. Behavior at poles and infinities follows SciPy 1.18
(`scipy.special.digamma`, `gammaln`, `betaln`), which consumers compare with.
"""
from std.math import lgamma, tan, floor, isnan, isinf
from std.sys.intrinsics import llvm_intrinsic
from std.utils.numerics import inf, nan

comptime _PI: Float64 = 3.141592653589793238462643383279502884
comptime _ASYMPTOTIC_START: Float64 = 10.0


@always_inline
def _log(x: Float64) -> Float64:
    # The pinned stdlib `std.math.log` Float64 polynomial is only accurate to
    # about 1e-10 relative (probe: log(10.1) off by 2.3e-10); the LLVM
    # intrinsic lowers to the platform libm and is correctly rounded in tests.
    return llvm_intrinsic["llvm.log", Float64, has_side_effect=False](x)


def digamma(x: Float64) -> Float64:
    """Return psi(x) = d/dx log Gamma(x) for a Float64 argument.

    Positive arguments are shifted upward with the recurrence
    psi(x) = psi(x + 1) - 1/x until x >= 10, then evaluated with the
    Bernoulli asymptotic series (seven terms, truncation below 1e-17
    relative). Negative non-integers use the reflection formula
    psi(x) = psi(1 - x) - pi / tan(pi x).

    Special values (SciPy convention): psi(+0) = -inf, psi(-0) = +inf,
    negative integers and -inf give NaN, +inf gives +inf, NaN propagates.
    Accuracy is a few ulps relative away from the roots of psi; near the
    roots (x ~ 1.4616, -0.5040, ...) the error is a few ulps *absolute*
    because the value itself vanishes there.
    """
    if isnan(x):
        return x
    if isinf(x):
        return inf[DType.float64]() if x > 0 else nan[DType.float64]()
    if x == 0:
        # Sign of zero selects the side of the pole, as in SciPy.
        return -inf[DType.float64]() if (1.0 / x) > 0 else inf[DType.float64]()
    if x < 0:
        if x == floor(x):
            return nan[DType.float64]()
        # Reduce pi*x to (-pi/2, pi/2] before tan for accuracy at large |x|.
        var reduced = x - floor(x + 0.5)
        return digamma(1.0 - x) - _PI / tan(_PI * reduced)
    var shift = Float64(0)
    var z = x
    while z < _ASYMPTOTIC_START:
        shift -= 1.0 / z
        z += 1.0
    var inv2 = 1.0 / (z * z)
    # Bernoulli numbers B_2k / (2k): 1/12, -1/120, 1/252, -1/240, 1/132,
    # -691/32760, 1/12 multiplying z^-2k (Horner form in z^-2).
    var series = inv2 * (
        1.0 / 12.0
        - inv2
        * (
            1.0 / 120.0
            - inv2
            * (
                1.0 / 252.0
                - inv2
                * (
                    1.0 / 240.0
                    - inv2
                    * (1.0 / 132.0 - inv2 * (691.0 / 32760.0 - inv2 / 12.0))
                )
            )
        )
    )
    return shift + _log(z) - 0.5 / z - series


def gammaln(x: Float64) -> Float64:
    """Return log|Gamma(x)| (SciPy `gammaln`), delegating to stdlib `lgamma`.

    Poles (zero and negative integers) give +inf; NaN propagates.
    """
    if isnan(x):
        return x
    if x <= 0 and x == floor(x):
        return inf[DType.float64]()
    return lgamma(x)


def betaln(a: Float64, b: Float64) -> Float64:
    """Return log|B(a, b)| = gammaln(a) + gammaln(b) - gammaln(a + b).

    Intended for positive arguments (Dirichlet/Beta normalizers). The larger
    argument's log-gamma is combined last to limit cancellation. For large
    arguments the absolute error grows like ulp(gammaln(a + b)); SciPy's
    extreme-ratio asymptotic branch (a > 1e6 * b) is not implemented, so such
    inputs carry that same absolute (not relative) accuracy.
    """
    if isnan(a) or isnan(b):
        return nan[DType.float64]()
    var big = a if a >= b else b
    var small = b if a >= b else a
    return gammaln(small) + (gammaln(big) - gammaln(big + small))
