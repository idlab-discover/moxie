"""UNIMPLEMENTED parity test: restored (file round-tripped) covariance estimators vs scikit-learn inference.

Intent: Moxie estimators saved to file and restored natively must reproduce scikit-learn's fitted
attributes and inference outputs (score, mahalanobis, predict, decision_function, score_samples, costs,
cv_results_) for the same configuration; the native result key set must equal the expected key set.

Scenarios (Float32 and Float64):
- X = [[0,0],[1,2],[3,-1],[2,4],[5,1],[-1,3]], probe = [[1,-1],[2,1],[4,5]];
  robust_X = normal(24,2) seed 37 + 4 outliers [[7,5],[-4,-7],[8,1],[2,-9]].
- `EmpiricalCovariance(store_precision=False)`, `ShrunkCovariance(shrinkage=.3)`,
  `LedoitWolf(block_size=2, assume_centered=True)`, `OAS(store_precision=False)` on X: score, mahalanobis,
  shrinkage_.
- `MinCovDet(store_precision=False, support_fraction=.75, random_state=0)`: score, mahalanobis, raw_location_,
  raw_covariance_, raw_support_, support_, dist_.
- `EllipticEnvelope(contamination=.2, random_state=0)`: offset_, predict, decision_function, score_samples,
  mahalanobis.
- `GraphicalLasso(alpha=.1, mode='lars', max_iter=70)` and `GraphicalLassoCV(alphas=[.2,.4,.1], cv=3,
  n_jobs=1, mode='lars')` on robust_X: score, mahalanobis, covariance_, precision_, location_, costs_,
  n_iter_; CV alpha_, alphas, split scores, mean/std test score.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32 3e-6 rtol/atol, Float64 1e-12 (well-conditioned fixture); supports, predict, n_iter exact.

Native side: tests/covariance/test_serialization.mojo (also covers malformed archives natively)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/covariance/serialization_parity.py`.
"""
