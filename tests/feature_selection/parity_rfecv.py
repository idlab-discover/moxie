"""UNIMPLEMENTED parity test: RFECV path/step semantics, custom scorers, warnings and routing on real models.

Intent: Moxie `RFECV[TestCV[E]]` over `LassoImportance` / `ElasticNetImportance` (Lasso/ElasticNet with
alpha=0.08, fit_intercept=False, max_iter=5000, tol=1e-9) vs `sklearn.feature_selection.RFECV` around the same
sklearn models. Compares support_, ranking_, n_features_, every cv_results_ key (n_features, split*_support,
split*_ranking exact; test scores close), predict, estimator_ coef_, final score, and the exact list of fit
warnings (sklearn "Found min_features_to_select=..." UserWarning). Native serial and n_jobs=2 output must be
identical. Native fit via `fit_named(x, y, [], sample_weight=..., score_metadata=...)`.

Scenarios (seed `RandomState(905)`, Float32 and Float64, both models):
- X = tile(hadamard(8)[:, 1:6], (5, 1)) (40x5, orthogonal), y = 4x0 - 2x2; default CV/scoring; (step,
  min_features_to_select) in (1,1), (2,1), (3,2), (0.4,1), (0.01,2), (20,1), (2,5), (1,9) -- fractional steps,
  step larger than n_features, min above n_features (warning).
- Custom scorer modes (`TestScore(mode)` in tests/feature_selection/rfecv_support.mojo) with step=2, min=1:
  1 constant 7 (ties -> pick fewest features), 2 score = n_features, 4 NaN at 3 features, 5 +inf, 6 -inf.
  Native scorer receives the fitted adapter and selected columns; sklearn reference score is computed the same
  way (`score(estimator_, transform(X), y)`), not through the RFECV wrapper.
- Random X (36,5), y = 0.3x0+2x1+0.4x2-3x3+0.2x4+0.5*noise, step=0.4; 1 or 2 outputs (y2 = -y + 0.1x0);
  unweighted or weighted: fit sample_weight linspace(0.5,2) and scorer test weights linspace(3,0.5) routed via
  metadata routing (`set_fit_request(sample_weight=True)`, `get_scorer("r2").set_score_request(
  sample_weight="test_weights")`); X reversed in both axes (negative-stride view); explicit `KFold(3)` splits
  passed as `SequentialCV(List[IndexSplit])`.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32 rtol 5e-5, atol 5e-6; Float64 rtol 3e-8, atol 3e-9; NaN equal. Supports, rankings, n_features,
  warnings exact; serial == parallel exact.

Native side: generated driver (builds/rfecv-parity/<dtype>/main.mojo, -O3 --fp-mode=contract=off) importing
tests/feature_selection/rfecv_support.mojo (`TestCV`, `TestScore`). Related checked-in native test:
tests/feature_selection/test_rfecv.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_rfecv.py`.
"""
