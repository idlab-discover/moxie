"""UNIMPLEMENTED parity test: least-angle importance adapters in SelectFromModel, RFE and RFECV.

Intent: `LarsImportance`, `LassoLarsImportance`, `LarsCVImportance`, `LassoLarsCVImportance`,
`LassoLarsICImportance` wrapping Moxie `Lars`/`LassoLars`/`LarsCV`/`LassoLarsCV`/`LassoLarsIC` vs the matching
`sklearn.linear_model` estimators inside `sklearn.feature_selection.SelectFromModel`, `RFE`, `RFECV`. Compares
adapter predict and coef_ importances, alpha_ (CV/IC), selector support, transform, estimator_ coef_,
threshold_, ranking_, predict, weighted score, and RFECV cv_results_.

Scenarios:
- Data: `default_rng(71)`, X normal (36, 4); coef [[4,-2.2],[-1.4,3.9],[0.7,0.45],[-0.35,0.6]] (IC: coef[-1,0]=0),
  y = X@coef + N(0, 0.08); single target except LassoLars (2 targets). Weights linspace(0.25, 1.75).
- Configs: Lars `n_nonzero_coefs=4`, LassoLars `alpha=0.04`, *CV `cv=3` (native `LinearCV(3)`),
  LassoLarsIC criterion in {aic, bic}; Float32 and Float64; RFECV run with n_jobs 1 and 2.
- Selectors: `SelectFromModel(model)`, `RFE(n_features_to_select=2, importance_getter="coef_")`, `RFECV(cv=3)`
  (native `SequentialCV(3)`); cv_results_ n_features (exact), mean/std/split{0,1,2}_test_score.
- Native contracts: adapter is not `WeightedSupervisedEstimator`; NotFittedError before fit; "requires y" for None;
  importances returns a copy; "coef_" error for importance_getter="feature_importances_"; clone unfitted and
  set_params(fit_intercept=False) does not leak; CV/IC reject 2-column y ("one-column") and keep state;
  LassoLarsIC on 2x4 data raises "noise_variance" and keeps state; prefit SFM snapshot unaffected by later
  coef_ mutation; SFM fit with sample_weight raises "does not support sample_weight" and keeps support.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32 rtol 5e-5, atol 3e-6; Float64 rtol 1e-9, atol 1e-10 (solver/reduction roundoff); masks, rankings,
  n_features exact.

Native side: generated drivers only (builds/least-angle-importance/<Model>[-criterion]-<dtype>.mojo, -O1
--fp-mode=contract=off, argv[1] = n_jobs).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_least_angle_importance.py`.
"""
