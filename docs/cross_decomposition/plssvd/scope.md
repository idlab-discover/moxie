# Scope and validation (dense only)

Implemented: PLSSVD fit/transform (single and paired)/fit_transform, scale on
and off, copy semantics, 1-D and 2-D y, Float32/Float64. Sparse input is
excluded (the dense-only porting scope; the reference has no sparse
branch). [Named dense inputs](../README.md#named-dense-inputs) retain fitted
feature names. Pandas output remains binding work.

The migrated suite contains five estimator contracts and 101 parity cases
against the recorded `_pls.py`, all datasets of the PLS child, k in
{1, 2, rank}, scale on/off, Float32, combined fit and projection scores and
copy=False input values, singleton-target broadcasting, and five error cases.
Tolerance 1e-10 scaled (observed <= 4.7e-14), 1e-5 for tiny/ill-conditioned
cases. Components beyond the rank of X.T @ y are checked for
orthonormality only; exact sign-tie or perturbation-sensitive references are
compared by score spectra.

See [the family guide](../README.md) for parity commands and report locations
and the [dense fit benchmark](../README.md#dense-fit-benchmark) for timing
PLSSVD.
