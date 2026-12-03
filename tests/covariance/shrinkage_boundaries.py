"""UNIMPLEMENTED parity test: Float32 LedoitWolf/OAS overflow, cancellation and failed-refit state vs scikit-learn.

Intent: Moxie Float32 `LedoitWolf` / `OAS` / `ledoit_wolf_shrinkage` match scikit-learn's Float32
intermediate arithmetic on boundary inputs: same success/failure outcome (error type), same
location_/covariance_/precision/shrinkage_/n_features_in_ (including zero/NaN/Inf classes), and on a failed
refit the prior covariance/precision are preserved.

Scenarios (all Float32, base = normal(17,3) seed 424):
- fixtures: ordinary, Fortran layout, reversed-stride rows, offset (+1e4), zero, constant 1e30,
  single_feature 1e19, single_sample, pairwise_tail normal(13,13), base * 10^k for k in
  {8,9,10,18,19,20,30} (overflow before/after normalization and squaring), isotropic +-I with 0/1/4 nextafter
  steps (binary cancellation), diabetes (standardized as in sklearn test_covariance.py; full and first 4
  features; use `sklearn.datasets.load_diabetes` raw data now), wide-blocks RandomState(0) normal(10,20).
- grid: estimator {LedoitWolf (block_size 1, 2, 1000), OAS} x assume_centered x store_precision x
  refit-after-prior-fit (prior data normal(19,p)).
- `ledoit_wolf_shrinkage(X, assume_centered, block_size)` coefficient.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- finite estimates rtol 3e-5 (native vs BLAS products), atol 3e-6 * max finite |x| (3e-6 for shrinkage);
  NaN equal; shrinkage and location exact for isotropic/zero/constant/single_feature/single_sample;
  failure outcomes and preserved state exact.

Native side: tests/covariance/shrinkage_boundary_driver.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/covariance/shrinkage_boundaries.py`.
"""
