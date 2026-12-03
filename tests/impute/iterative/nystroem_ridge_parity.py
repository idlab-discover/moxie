"""UNIMPLEMENTED parity test: `IterativeImputer(make_pipeline(Nystroem, Ridge))` gallery configuration.

Intent: Moxie `IterativeImputer` with a `make_pipeline(Nystroem(kernel="polynomial", degree=2, random_state=0),
Ridge(alpha=1e4))` estimator must match scikit-learn: `n_iter_`, `n_features_with_missing_`, imputation sequence
(feat_idx, neighbor_feat_idx), Nystroem `component_indices_` per step, training fills and held-out replay with
observed cells unchanged, including singular Nystroem Gram matrices.

Scenarios:
- fixture(start, rows, dtype, repeated_basis): 3 columns, values = (((p+3)*(p+17j+8)) % 67)/4, NaN where
  i%5 == j (training only for j < 2); repeated_basis uses p = i%4 in training (exact row repetitions), divides by
  16 and masks only i%5==0, j<2.
- IterativeImputer(random_state=0, max_iter=40, tol=1e-1), "n_components > n_samples" warning ignored; query =
  fixture(17, 7).
- cases: full-rank (Float32, 6 rows), duplicate-basis (Float32, 17 rows, repeated basis: 4 unique components, 13
  component indices, singular Gram even after Float32 rounding), rank-deficient (Float64, 17 rows).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- fills Float32 atol=rtol=3e-4, Float64 5e-8; sequence, neighbor and basis indices exact; observed cells exact.

Native side: tests/impute/iterative/integration/nystroem_ridge.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/impute/iterative/nystroem_ridge_parity.py`.
"""
