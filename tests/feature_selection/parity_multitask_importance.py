"""UNIMPLEMENTED parity test: multi-task coordinate-descent importance adapters in SFM, RFE and RFECV.

Intent: `MultiTaskLassoImportance` / `MultiTaskElasticNetImportance` wrapping Moxie `MultiTaskLasso` /
`MultiTaskElasticNet` inside `SelectFromModel(importance_getter="coef_")`, `RFE(n_features_to_select=2)` and
`RFECV(cv=3)` (native `SequentialCV(3)`, n_jobs 1 and 2) vs `sklearn.feature_selection` around the sklearn
models. Compares adapter predict and coef_, support, transform, estimator_ coef_, threshold_, ranking_,
predict, score (weighted for RFE) and RFECV cv_results_ (n_features, mean/std/split{0,1,2}_test_score).

Scenarios:
- Data: `RandomState(34)`, X normal (36, 4), noise N(0,0.1); 2-target y with signal in every column (keeps the
  RFECV maximum separated from ties): y0 = 1.2+0.4x0+4x1-0.7x2-2x3+noise, y1 = -0.8-0.3x0+3x1+0.6x2+2x3-2noise.
  weights linspace(0.3, 1.7). X/y/weights passed as reversed strided views with nonzero offset.
- Models: alpha=0.15, max_iter=5000, tol 1e-6 (f32) / 1e-10 (f64); MultiTaskElasticNet l1_ratio=1.0.
  Float32 and Float64. SFM and RFE weighted, RFECV unweighted.
- Native contracts: adapter is `WeightedSupervisedEstimator`; NotFittedError; "requires y"; "expose coef_" for
  feature_importances_; importances are owned copies; prefit SFM support; clone + set_params(alpha=0.4) does
  not leak; RFECV fit with mismatched y raises "inconsistent numbers of samples" and keeps support_.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32 rtol 5e-5, atol 3e-6; Float64 rtol 3e-8, atol 2e-9 (CD solver/reduction roundoff); masks,
  rankings, n_features exact.

Native side: generated drivers only (builds/multitask-importance/<Model>-<dtype>.mojo, -O1
--fp-mode=contract=off, argv[1] = n_jobs).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_multitask_importance.py`.
"""
