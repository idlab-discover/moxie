"""UNIMPLEMENTED parity test: `IterativeImputer(RandomForestRegressor)` gallery configuration vs scikit-learn.

Intent: Moxie `IterativeImputer` with a bootstrapped `RandomForestRegressor` estimator must match scikit-learn
exactly in structure and to rounding in values: `n_iter_`, `n_features_with_missing_`, imputation sequence
(feat_idx, estimator n_features_in_, number of trees, neighbor_feat_idx), per-tree `random_state` seeds, training
fills and held-out replay with observed cells unchanged. (The old check required the installed forest/tree sources
to be byte-identical to the pin; with plain 1.9.1 the forest seeds and splits must be re-verified.)

Scenarios:
- fixture(start, rows): i = start..start+rows, columns [i, i**2/32, i**3/1024] (Float64), NaN where i%7 == j
  (training only for j < 2); train = fixture(0, 32), query = fixture(32, 7).
- IterativeImputer(estimator=RandomForestRegressor(n_estimators=5, max_depth=10, bootstrap=True,
  max_samples=0.5, n_jobs=2, random_state=0), random_state=0, max_iter=40, tol=1e-1).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- fills atol=rtol=2e-14 (Float64); counts, sequence, tree seeds and observed cells exact.

Native side: tests/impute/iterative/integration/random_forest.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/impute/iterative/random_forest_parity.py`.
"""
