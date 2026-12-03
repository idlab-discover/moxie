"""UNIMPLEMENTED parity test: native GraphicalLasso / graphical_lasso (cd and lars) vs scikit-learn.

Intent: numerical agreement of Moxie `GraphicalLasso` and `graphical_lasso` with scikit-learn for
mode in {'cd', 'lars'}: both follow identical iterate sequences (native `_enet_gram.mojo` ports
`enet_coordinate_descent_gram`), so location_, covariance_, get_precision(), costs_, score(X_test),
mahalanobis(X_test) agree to accumulated rounding and n_iter_ matches exactly. Raised errors must coincide
(e.g. FloatingPointError on ill-conditioning). The old runner also ran graphical/lars_parity.py first.

Scenarios:
- kinds (n, p, alpha, max_iter), data ~ MVN with tridiagonal precision (off-diag .4) + uniform offset,
  seed 700 + 10*kind_index + seed, MOXIE_PARITY_SEEDS default 3: small (50,4,.1,100),
  sparse_graph (200,8,.05,100), strong (40,5,.5,100), wide (10,12,.3,100), few_iter (80,6,.01,3),
  weak_penalty (100,6,1e-3,100), two_features (50,2,.1,100); Float64 and Float32.
- `GraphicalLasso(alpha, assume_centered in {False, True}, max_iter, mode)`.
- `graphical_lasso(emp_cov, alpha or 0.0, return_costs=True, return_n_iter=True, mode)`.
- sklearn Float32 precomputed path raised 'Buffer dtype mismatch'; such cases were counted as
  reference-unsupported and skipped (see graphical_extensions.py for the widened Float32 check).
- alpha=0 on numerically singular emp_cov (cond > 1e10): rounding noise in both, only counted.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float64: 1e-10 * max(1, kappa/1e2) * max|expected|; Float32: 1e-6 * same (kappa = cond of reference
  covariance); costs elementwise with the same bound; n_iter exact.

Native side: tests/covariance/graphical/parity_driver.mojo (also graphical/lars_parity_driver.mojo via lars)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/covariance/graphical/parity.py`.
"""
