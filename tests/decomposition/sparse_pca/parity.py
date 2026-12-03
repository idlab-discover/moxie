"""UNIMPLEMENTED parity test: `SparsePCA` and `MiniBatchSparsePCA` versus scikit-learn.

Intent: numerical agreement of Moxie's dense `SparsePCA` / `MiniBatchSparsePCA` (fit_transform, transform on held-out
rows, inverse_transform, components_, mean_, error_ for batch, n_iter_, n_components_, n_features_in_, feature names,
callback step/`batch_cost` sequence for online) with `sklearn.decomposition.SparsePCA` / `MiniBatchSparsePCA`,
after a native serialization round trip.

Scenarios (Float32 and Float64; RandomState(43): x 9x6 + arange(6)/2, held 4x6, warm U 9x3 / V 3x6;
zero_rows = zeros + arange(6); defaults n_components=3, alpha=.4, ridge_alpha=.01, method lars, max_iter=4, tol=0,
random_state=12, batch_size=3):
- batch: lars, cd, converged (tol .02, max_iter 30), inferred-count (None), overcomplete (8, ridge_alpha .3),
  warm (U_init/V_init), warm-zero-iterations, unregularized (warm, max_iter 0, ridge_alpha 0), all-zero-loadings
  (zero_rows, ridge_alpha 0), single-feature (x[:, :1], count 1), single-sample (x[:1], count 2), single-cell.
- online: lars, cd, shuffled, inferred-count, overcomplete (x[:5], 8, ridge_alpha .3), no-improvement
  (max_no_improvement 0, max_iter 30), dictionary-tolerance (tol 10, max_iter 30), all-zero-loadings, zero-epochs,
  single-sample, single-cell.
- Old pin's ridge solver squeezed single-row codes to 1-D; reshape to (1, k) before comparing.
- Expected dtype: input dtype, except batch Float32 with n_components > min(x.shape) where sklearn pads the SVD
  init with Float64 zeros and outputs (other than mean_) are Float64; native stays in the input dtype.
- ConvergenceWarning ignored.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32 3e-4, Float64 2e-7; n_iter / n_components / n_features_in exact.

Native side: tests/decomposition/sparse_pca/driver.mojo (plus serialization.mojo in the same folder);
helpers tests/decomposition/support/decomposition_testing.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/decomposition/sparse_pca/parity.py`.
"""
