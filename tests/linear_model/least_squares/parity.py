"""UNIMPLEMENTED parity test: `LinearRegression` (OLS and NNLS) versus scikit-learn.

Intent: agreement of Moxie `LinearRegression` (coef_, intercept_, predict, score on held-out rows, rank_ exact,
singular_) with `sklearn.linear_model.LinearRegression(fit_intercept, positive, tol)`, including sample weights,
multi-target, rank deficiency and the `tol` singular-value cutoff. Contracts: coef_ keeps the input dtype (sklearn
keeps NNLS's Float64 coef_ when positive and no intercept; the native side always uses the input dtype); native
intercept_ is always (n_targets,) where sklearn stores scalar 0.0 without intercept (documented divergence);
positive fits expose no rank_/singular_ on either side. Every case must produce a native result.

Scenarios (numpy default_rng(20260926); each in Float64 and Float32; dataset(n,p,k): y = X B + .5 + .1 noise,
7 prediction rows Z with noiseless yz; default tol 1e-6):
- fit_intercept T/F: tall 30x5, wide 5x12, multi 25x4 (3 targets), weighted 30x5 (uniform(0,3), ~20% zeroed),
  positive 20x6 (2 targets, NNLS), positive-weighted (uniform(.5,2)).
- rank-deficient 12x4 (col3 = col0 + col1); ill-conditioned 15x4 (col3 = col0 + 1e-7 noise, cond ~1e7) and the same
  with tol 1e-3 (cutoff); tiny [[1],[3]] -> [3,7]; single-sample [[1,1]] -> [2] without intercept; column-target
  (n,1) y; constant-feature (extra ones column).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- rtol t, atol t*max(1, max|y|) on coef/intercept/pred; score uses 10t for both. t = 1e-8 Float64 (gelsd vs
  one-sided Jacobi SVD rounding), 3e-4 Float32 (sklearn solves in float32 LAPACK, native accumulates in Float64).
- ill-conditioned (cond ~1e7, error ~ cond*eps): Float64 t = 1e-5; Float32 skips coef/intercept and allows 5e-2 on
  predictions (score .5).
- singular_: rtol t (3e-4 fallback), atol t*max(singular_); rank_ exact.

Native side: tests/linear_model/least_squares/parity_driver.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/least_squares/parity.py`.
"""
