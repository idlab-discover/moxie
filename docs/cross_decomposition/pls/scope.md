# Scope and validation (dense only)

Implemented: PLSRegression, PLSCanonical (nipals and svd), CCA, with every
native branch of the reference `_PLS.fit/transform/inverse_transform/predict/
fit_transform/score`: modes A/B, both deflation modes, scale=True/False,
copy semantics, 1-D and 2-D targets, max_iter/tol diagnostics, constant
residual early stop, Float32/Float64 inputs. Sparse input is excluded by
the dense-only porting scope (the reference has no sparse branch either);
it is never densified. PLS and CCA expose native score-weight requests and
retain fitted names for [named dense inputs](../README.md#named-dense-inputs).
Automatic parent forwarding, pandas output and Python pickling require
shared support.

The migrated suite contains 15 estimator contracts, six engine tests and
133 parity cases against the recorded
`_pls.py` executed from the reference checkout: tall/wide/tiny/two-sample,
ill-conditioned, constant columns/targets, 1-D y, max_iter=2, full-rank,
copy=False paths including combined fit and projection, Float32 and 11
invalid-input/parameter error cases.
Tolerance is 1e-10 scaled (observed 8.01e-14) and 1e-5 in ill-conditioned
cases (observed 1.36e-8, reference self-sensitivity ~1e-6). Thirteen cases whose
reference changes by more than its tolerance under a 1e-13 input
perturbation (degenerate canonical correlations, exact sign ties, rank below
k) are compared by shapes, finiteness and per-component objective values.

See [the family guide](../README.md) for parity commands and report locations
and the [dense fit benchmark](../README.md#dense-fit-benchmark) for timing
PLSRegression, CCA and both PLSCanonical algorithms.
