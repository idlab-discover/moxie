"""UNIMPLEMENTED parity test: native Float32 graphical-lasso CD and CV vs a Float64-widened scikit-learn reference.

Intent: Moxie supports Float32 `graphical_lasso` / `GraphicalLasso` / `GraphicalLassoCV` with mode='cd',
where scikit-learn failed ('Buffer dtype mismatch' ValueError in the Cython Gram kernel). First observe
whether sklearn still fails on the raw Float32 input (old test asserted it did; if 1.9.1 accepts Float32,
switch to direct Float32 parity). Then validate native Float32 against sklearn run on the same
Float32-rounded data cast to Float64 (explicitly labelled extension, not raw Float32 parity).

Scenarios:
- seeds 310 and 1510: X = normal(53,4) Float32, col1 += .6 col0; empirical = X.T X / n (uncentered).
- `graphical_lasso(empirical, alpha=.1)` covariance/precision.
- `GraphicalLasso(alpha=.1, assume_centered in {False, True})`: covariance_, precision_, score(X[:5]).
- `GraphicalLassoCV(alphas=[.3,.1,.03], cv=3, assume_centered in {False, True})`: alpha_ exact,
  covariance_, precision_, cv_results_['mean_test_score'].

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- rtol 2e-5, atol 2e-6 (Float32 iterates vs Float64 reference); alpha_ exact.

Native side: `builds/audit_graphical_driver` / `builds/audit_cv_driver` (missing as named; same input format
as tests/covariance/graphical/parity_driver.mojo and tests/covariance/graphical/cv_parity_driver.mojo).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/covariance/graphical_extensions.py`.
"""
