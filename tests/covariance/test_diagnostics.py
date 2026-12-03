"""UNIMPLEMENTED native contract test: covariance warning transport and verbose output.

Intent: native warnings are emitted as category-prefixed stderr lines and verbose progress on stdout (no
Python runtime in the library). Checks categories, counts and message stems per estimator, plus graphical
zero-iteration warnings and quiet converged fits. Native contract only; needs no sklearn reference
(audit.py's diagnostics section compares the same cases against scikit-learn warnings).

Scenarios (Float64, X = normal(40,2)+[1,-2] seed 44, audit_driver kinds 0-7, verbose):
- kinds 0-3 (Empirical, Shrunk, LedoitWolf, OAS) on 1 row: 'UserWarning:' 'Only one sample available'
  once (twice for LedoitWolf); no stdout.
- kinds 4-5 (MinCovDet, EllipticEnvelope) on duplicated column: UserWarning 'not full rank'; no stdout.
- kind 6 (GraphicalLasso max_iter=1): exactly one 'ConvergenceWarning:' 'did not converge after 1 iteration';
  stdout has '[graphical_lasso] Iteration 0' with 'cost' and 'dual gap'.
- kind 7 (GraphicalLassoCV): one ConvergenceWarning (none from the CV grid), stderr has
  '[GraphicalLassoCV] Done refinement'; no stdout.
- graphical driver, alpha=10, cd: max_iter=0 -> exactly 3 ConvergenceWarnings (positive-alpha solves; alpha=0
  returns directly); max_iter=100 -> none; never '[graphical_lasso]' on stdout.

Native side: tests/covariance/audit_driver.mojo; `builds/audit_graphical_driver` (missing as named; same input
format as tests/covariance/graphical/parity_driver.mojo).

Reimplement as a native-contract test (subprocess on the built drivers); no sklearn reference needed.
Previous implementation: `git show c20b35f3:tests/covariance/test_diagnostics.py`.
"""
