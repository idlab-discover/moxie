"""UNIMPLEMENTED parity test: orthogonal-matching-pursuit importance adapters in SFM, RFE and RFECV.

Intent: `OrthogonalMatchingPursuitImportance` / `OrthogonalMatchingPursuitCVImportance` wrapping Moxie
`OrthogonalMatchingPursuit` / `OrthogonalMatchingPursuitCV` inside `SelectFromModel(importance_getter="coef_")`,
`RFE(n_features_to_select=2)` and `RFECV(cv=3, min_features_to_select=2)` (native `SequentialCV(3)`, n_jobs 1/2)
vs the sklearn equivalents. Compares adapter n_features_in_, n_nonzero_coefs_, predict, coef_ (also refit with
fit_intercept=False), support, transform, estimator_ coef_, threshold_, ranking_, predict, weighted score of
estimator_ on transformed X, and RFECV cv_results_ (n_features, mean/std/split{0,1,2}_test_score).

Scenarios:
- Data: `default_rng(71)`, X normal (36, 5); coef [[4,-2.2],[-1.4,3.9],[0.7,0.45],[-0.35,0.6],[0,0]],
  y = X@coef + N(0,0.08); OMP uses the 2-target y, OMPCV uses column 0. weights linspace(0.25, 1.75).
- OMP(n_nonzero_coefs=2) and OMPCV(cv=3) (native `OMPCV(3)`, n_jobs from argv); Float32 and Float64.
- Native contracts: adapter is not `WeightedSupervisedEstimator`; NotFittedError; "requires y"; importances are
  owned copies; "coef_" error for feature_importances_; clone + set_params(fit_intercept=False) does not leak;
  prefit SFM unaffected by later coef_ mutation; OMPCV inside RFE(n_features_to_select=1) raises
  "at least two features"; SFM fit with sample_weight raises "does not support sample_weight" and keeps support.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32 rtol 5e-5, atol 3e-6; Float64 rtol 1e-9, atol 1e-10; masks, rankings, counts exact.

Native side: generated drivers only (builds/omp-importance/<Model>-<dtype>.mojo, -O1 --fp-mode=contract=off,
argv[1] = n_jobs).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_omp_importance.py`.
"""
