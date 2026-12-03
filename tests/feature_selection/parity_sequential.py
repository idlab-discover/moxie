"""UNIMPLEMENTED parity test: SequentialFeatureSelector direction/count/tol semantics on real models.

Intent: Moxie `SequentialFeatureSelector[DenseSupervisedCV[Model, dt]]` over Lasso / ElasticNet (alpha=0.08,
fit_intercept=False, max_iter=5000, tol=1e-9) vs `sklearn.feature_selection.SequentialFeatureSelector(...,
n_jobs=2)` (threading backend). Compares support, n_features_to_select_ (= selected count), and
`cross_val_score` of the estimator on the selected columns (native `moxie.model_selection._validation.
cross_val_score` with the same splits and weights). Native serial and n_jobs=2 output must be identical.

Scenarios (seed `RandomState(713)`, Float32 and Float64, both models):
- X = tile(hadamard(8)[:, 1:6], (5, 1)), y = 4x0 - 2x2, default cv=5; forward and backward with
  (n_features_to_select, tol) in (1,None), (3,None), (0.5,None), (1.0,None), ("auto",None), ("auto",0.01),
  plus forward (0.01,None) and backward ("auto",-0.01) (negative tol for backward).
- Random X (24,4), 2-target y = (2x1+0.2x2, -3x3+0.1x0): backward, count 2, X reversed in both axes
  (negative-stride view), explicit `KFold(3)` splits via `SequentialCV(List[IndexSplit])`.
- Same X, forward, count 2, single target, sample_weight linspace(0.5,2) routed to fit and score via metadata
  routing (`set_fit_request` / `set_score_request`); native `fit_named(..., fit_metadata=w, score_metadata=w)`.
- cv_scores compared only when the support is non-empty.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- cv scores: Float32 rtol 5e-5 (atol 5e-6), Float64 rtol 3e-8 (atol 3e-9); support and counts exact; serial ==
  parallel exact.

Native side: generated driver (builds/sequential-parity/main.mojo). Related checked-in native test:
tests/feature_selection/test_sequential.mojo (with tests/feature_selection/sequential_support.mojo).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_sequential.py`.
"""
