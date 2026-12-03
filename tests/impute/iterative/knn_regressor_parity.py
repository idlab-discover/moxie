"""UNIMPLEMENTED parity test: `IterativeImputer(KNeighborsRegressor)` training fills and replay vs scikit-learn.

Intent: Moxie `IterativeImputer` with a `KNeighborsRegressor(n_neighbors=10)` estimator must match
`sklearn.impute.IterativeImputer` + `sklearn.neighbors.KNeighborsRegressor`: `n_iter_`,
`n_features_with_missing_`, imputation sequence (feat_idx, estimator n_features_in_, n_samples_fit_), training
fill values and held-out replay; observed cells must be returned unchanged. Its `matrix` parser was also reused by
random_forest_parity.py.

Scenarios:
- fixture(start, rows, dtype): 4 columns, values = (((i+3)*(i+17j+8)*(j+9)) % 251)/8; NaN where i%4 == (j+1)%4
  (in training only for j < 3, so column 3 is complete in training but missing in queries).
- train = fixture(0, 32), query = fixture(32, 7); IterativeImputer(estimator=KNeighborsRegressor(n_neighbors=10),
  random_state=0, max_iter=40, tol=1e-2), ConvergenceWarning ignored; Float32 and Float64.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32 atol=rtol=3e-6, Float64 2e-12; observed cells, counts and sequence exact.

Native side: tests/impute/iterative/integration/knn_regressor.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/impute/iterative/knn_regressor_parity.py`.
"""
