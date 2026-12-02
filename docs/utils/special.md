# Special functions (`moxie._special`)

`moxie._special` (`src/moxie/_special/`) holds every scalar special function the
estimators use. scikit-learn takes these from `scipy.special`; Moxie keeps them
private. Import from the package:

```mojo
from moxie._special import gammainc, gammaincc, gammaincinv, gammainccinv
from moxie._special import digamma, gammaln, betaln, bessel_kv, bessel_kv_scaled

def main() raises:
    print(gammainc(Float64(0.5), Float64(1)))  # approximately 0.842700792949715
```

| Module | Functions | Consumers |
| --- | --- | --- |
| `incomplete_gamma` | `gammainc` (Float64 and Float32), `gammaincc`, `gammaincinv`, `gammainccinv` | KernelDensity tophat sampling, MinCovDet chi-squared quantiles |
| `gamma` | `digamma`, `gammaln`, `betaln` | Bayesian mixtures |
| `bessel` | `bessel_kv` (SciPy `kv`), `bessel_kv_scaled` (`kve`) | Matérn kernel of general order |

All are scalar CPU functions that allocate nothing and raise
`moxie._linalg.NumericalError` (kinds `domain`, `nonfinite_input`,
`nonfinite_output`, `nonconvergence`) instead of returning NaN outside their
domain. No array broadcasting is provided; dense consumers apply them over
NuMojo storage.

Provenance: the incomplete gamma P kernel was Moxie's `shared/special`. Its Q
and inverses, `gamma` and `bessel` came from mojo-linalg branches
`feat/covariance-incomplete-gamma` (be27952), `feat/mixture-digamma` (314f0b1)
and `feat/gaussian_process-special` (67e453f).

## Regularized incomplete gamma

`gammainc(a, x)` is P(a, x), `gammaincc(a, x)` is Q(a, x) = 1 - P, and the
inverses solve for x. Chi-squared follows: `chi2.cdf(x, k) = gammainc(k/2, x/2)`,
`chi2.ppf(p, k) = 2*gammaincinv(k/2, p)`, `chi2.isf(q, k) = 2*gammainccinv(k/2, q)`.
Float32 `gammainc` widens to Float64 and rounds once on return.

Require finite `a > 0` and `x >= 0`; `x = +inf` gives P = 1 and Q = 0, and
`x = 0` gives P = 0. Inverse probabilities must lie in [0, 1]; the endpoints
return 0 or +inf exactly. Other inputs raise `domain`. This explicit
validation differs from SciPy's ufunc NaN conventions outside the domain.

One evaluation serves both tails: an adaptive compensated series for
x <= a or x - a < 1, otherwise the Legendre continued fraction (modified Lentz).
Each branch forms its own small tail directly and the other with `expm1`. A
Stirling correction stabilizes the prefactor near x = a for a >= 16, and
Chernoff bounds return the saturated tail where the result is below half a
subnormal (P) or half an ulp of one. Iteration stops at 100000 terms with
`nonconvergence`; very large a near x = a can reach it. The inverses run Halley
iterations on the smaller tail from a Wilson-Hilferty (a > 1) or power-law
(a <= 1) start until the relative step is below 4 eps.

**Why this P (deduplication, 2026-12-02).** The two former copies were compared
against SciPy 1.18.1, with 60-digit mpmath where SciPy truncates or underflows,
on the 14,786-point `shared/special` grid and the 552-point mojo-linalg fixture
grid. The `shared/special` kernel had max relative error 3.3e-12 and no point
above 1e-10; the mojo-linalg kernel had 267 points above 1e-10 and one domain
failure (a = 5e-324). On mojo-linalg's own grid: 5.2e-14 versus 3.0e-13. The
inverses are unchanged on its fixture (max 4.8e-14 versus 3.8e-14).
**Known limit:** Q in the series branch is formed from P, so for tiny shapes
(a < 5e-7, x <= 1) where P is within rounding of one, Q keeps only its absolute
accuracy (about 1e-16); 999 grid points there exceed 1e-10 relative (1453 with
the old code). No current caller evaluates Q there; SciPy's small-shape
`igamc_series` would fix it.

## Gamma family

| Call | Behavior |
| --- | --- |
| `digamma(x)` | psi(x): recurrence to x >= 10, seven-term Bernoulli asymptotic series; reflection for negative non-integers |
| `gammaln(x)` | log abs Gamma(x) via stdlib `lgamma`; poles give +inf |
| `betaln(a, b)` | `gammaln(min) + (gammaln(max) - gammaln(a + b))` |

Special values follow SciPy 1.18: `digamma(+0) = -inf`, `digamma(-0) = +inf`,
negative integers and `-inf` give NaN, `+inf` gives `+inf`, NaN propagates.
Away from the roots of psi the error is a few ulps relative; near the roots it
is a few ulps absolute. `betaln` has absolute accuracy on the order of
ulp(gammaln(a + b)); SciPy's asymptotic branch for a > 1e6 b is not implemented.
`tests/_special/gamma.mojo` compares 20 embedded SciPy 1.18.1 values
(1e-14 relative plus 1e-15 absolute; betaln 1e-13 relative plus
4e-16 |gammaln(a+b)|) and checks poles, symmetry and the recurrence.

## Modified Bessel function of the second kind

`bessel_kv(nu, x)` is K_nu(x); `bessel_kv_scaled(nu, x)` is exp(x) K_nu(x).
The order is reduced to mu in [-1/2, 1/2). Temme's series (x <= 2, with the
Taylor series of 1/Gamma) or Steed's continued fraction CF2 (x > 2) gives the
pair at mu, and stable forward recurrence reaches nu (Temme 1975; Numerical
Recipes `bessik`, K half only). For x > 700, `bessel_kv` forms
exp(log(kve) - x) to avoid intermediate underflow.

| Input | Result |
| --- | --- |
| x > 0, finite nu | K_nu(x); +inf on overflow; underflows to 0 for large x |
| x == 0 | +inf |
| x == +inf | 0 |
| infinite nu, x > 0 | +inf |
| x < 0 | raises `domain` (SciPy returns NaN) |
| NaN nu or x | raises `nonfinite_input` |

`tests/_special/bessel_parity.py` evaluates 4,326 (nu, x) pairs around the order
and argument switches against SciPy `kv`/`kve` (1e-13 relative) and 40-digit
mpmath (2e-14). Measured 2026-12-02: native versus mpmath 6.5e-15, versus SciPy
8.4e-14 (SciPy's own error against mpmath is 8.6e-14).

## Validation

Tests live in `tests/_special/`. Run `pixi run test _special` for the native
contracts (`contracts`, `incomplete_gamma`, `gamma`, `bessel`) and
`pixi run parity special` for `parity.py` (SciPy grid and the pinned sklearn
KDE `sample` body), `incomplete_gamma_parity.py` (persisted 2300-case SciPy
fixture, 5e-13; regenerate with `incomplete_gamma_reference.py`) and
`bessel_parity.py`. The parity scripts need `mpmath`, which the Pixi
environment does not provide; put it on `PYTHONPATH` until it is added.
The raw deduplication comparison is kept under `docs/private/special/`.

## Scalar Float64 exp and log

Run `pixi run parity special` (which builds `builds/tests/_special/libm_driver`),
then `pixi run python tests/_special/libm_accuracy.py`, to compile Numax `exp` and Mojo 1.2 `std.math.log` and
compare their scalar CPU results with Python `decimal` at 100-digit precision,
rounded to binary64. Input and output fixtures preserve the binary64 bit
patterns, including signed zeros and subnormals. The one-ULP bound applies to
the deterministic test cases, which cover representable neighbors of range
reduction boundaries, values near one for `log`, random inputs and extreme
magnitudes.

The check also requires `exp(±0) = 1`, `exp(-inf) = +0`,
`exp(+inf) = +inf`, `log(±0) = -inf`, `log(1) = +0`, and
`log(+inf) = +inf`. NaN inputs and negative arguments to `log` produce
NaN. The test checks underflow to zero and overflow to infinity at the
sampled boundaries. This is CPU evidence for the scalar Float64 overloads. On 2026-12-01 (Mojo
1.2.0) both passed: exp 10,409 values and log 10,249 values, max 1 ULP.

## Accuracy and references

The parity suite covers shapes through 1e8, subnormal inputs, branch transitions,
small probabilities and saturated tails in both dtypes. Float64 uses relative
error 1e-11, Float32 3e-7, plus 16 smallest-subnormal units for rounding near
underflow. The looser Float64 bound accounts for reference-prefactor cancellation
in deep tails; selected independent 60-digit checks use 3e-12. These are tested
tolerances, not a uniform error theorem.

SciPy is the primary oracle (as in sklearn). Extreme regimes use independent
60-digit mpmath references: subnormal shapes/probabilities where SciPy's
prefactor underflows, and large-shape lower tails where its finite series
truncates. Those differences
are numerical accuracy corrections rather than bit-for-bit SciPy compatibility.
The suite also executes the pinned sklearn tophat sample body with only its gamma
call substituted, covering weighted/unweighted sampling in dimensions 1–1000.
This does not claim implementation of the neighbors estimator.

Mathematics: [DLMF series](https://dlmf.nist.gov/8.7),
[continued fractions](https://dlmf.nist.gov/8.9), and
[Stirling expansion](https://dlmf.nist.gov/5.11).
SciPy's gamma source and Numax's bounded series inform the choice of regimes;
the adaptive glue is local Mojo code, and Numax primitives are consumed unchanged.

To measure scalar cost after validation:

```sh
pixi run parity special   # builds builds/tests/_special/benchmark
pixi run python tests/_special/benchmark.py --processes 1 --values 2 --warmups 1 \
  --min-time 0.01 --affinity 0 -o benchmarks/gammainc.json
```

This is a serial, allocation-free scalar API. Iterations depend on the inputs;
large shapes near the transition are more expensive. SIMD/batch parallelism and
large-shape asymptotic acceleration are separate work, not performance claims.
