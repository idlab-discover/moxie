"""UNIMPLEMENTED parity test: native empirical / fixed-shrinkage covariance vs scikit-learn.

Intent: numerical agreement of Moxie `EmpiricalCovariance`, `ShrunkCovariance`, `empirical_covariance`,
`shrunk_covariance`, `log_likelihood`, `fast_logdet` and `error_norm` with the scikit-learn equivalents,
for both `assume_centered` and `store_precision` values: location_, covariance_, get_precision(),
score(X_test), mahalanobis(X_test).

Scenarios:
- dataset kinds (seed 1000*kind_index + seed, MOXIE_PARITY_SEEDS default 3): tall (60,4) mixed + offset,
  square (12,10), wide (5,8), one_by_one, two_by_one, single_sample (1,3), constant_column, ill_conditioned
  (two columns differing by 1e-4 noise), offset (1e4 + N(0,1)); Float64 and Float32.
- X_test 7 rows (3 for tiny kinds); shrinkage cycles 0.0 / 0.37 / 1.0 by seed.
- `fast_logdet(covariance_)`, `log_likelihood(empirical_covariance(X_test), precision)`.
- `error_norm(comparison SPD, norm in {frobenius, spectral}, scaling, squared)` (all 8 combos).
- `shrunk_covariance` on a batch of 3 SPD matrices and on a single matrix.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1; eps = dtype unit roundoff):
- location / covariance: 4 n eps * max|X - mean|^2 scale (+4 eps * magnitude).
- precision: 50 p eps kappa |P| (kappa = effective condition number over eigenvalues kept by the pinvh cutoff).
- Mahalanobis / score: same plus location term 2 sqrt(d lam_max(P)) dm sqrt(p) + lam_max dm^2 p,
  dm = n eps max|X| (NumPy Float32 means accumulate in Float32).
- rank-deficient precision scores: degenerate, only required to be -inf or finite.
- error norms: 100 p eps relative to squared (or unsquared) input scale.

Native side: tests/covariance/empirical/parity_driver.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/covariance/empirical/parity.py`.
"""
