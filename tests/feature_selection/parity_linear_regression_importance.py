"""UNIMPLEMENTED parity test: linear-regressor coefficient adapters in SelectFromModel, RFE and RFECV.

Intent: Moxie `<Model>Importance` adapters (and a typed generic `DenseFeatureImportance`) wrapping Moxie
regressors, composed with `SelectFromModel`, `RFE(n_features_to_select=2, importance_getter="coef_")` and
`RFECV(cv=3)` (native `SequentialCV(3)`), vs `sklearn.feature_selection` around the matching sklearn regressor.
Compares support (exact), transform, estimator_ coef_, alpha_/l1_ratio_ (CV models), threshold_, ranking_
(exact), predict, score (weighted for SFM/RFE) and full RFECV cv_results_ (n_features/support/ranking exact,
scores close). One run per model (CLI flag), Float32 and Float64.

Scenarios:
- Data: `default_rng(146)`, X normal (24, 4); y = X @ [[5,0.4],[1.7,-3],[-0.5,2.1],[0.2,0.1]] + noise
  (sd 0.7 for RidgeCV, else 0.14); vector target = column 0; weights linspace(0.25, 2.0). SFM/RFE fit weighted,
  RFECV unweighted.
- LinearRegression (vector + multioutput, `-O3`) and BayesianRidge (vector).
- LinearSVR(C=0.7, epsilon=0.15, dual=False, tol=1e-9, max_iter=5000, random_state=11,
  loss="squared_epsilon_insensitive"): X/y/weights as reversed strided views with nonzero offset; Float64
  coef/predict; NotFittedError, "LinearSVR requires y", bad y shape ValueError; set_params(C=0.9) survives
  clone; weighted refit predict/score; importances are owned copies; prefit snapshot independent.
- RidgeCV(alphas=[0.01,0.1,0.4,1,3,10]): Float32 vector with cv=3, Float64 multioutput with
  alpha_per_target=True (alpha_ list); "expects auto or coef_"; scoring="accuracy" rejected ("unsupported
  RidgeCV regression scorer"); set alphas=0.5 + neg_mean_squared_error, refit on 2-column strided view;
  RFE and RFECV pick different alpha_ (feature removal changes alpha).
- LassoCV / ElasticNetCV (precompute=False) / MultiTaskLassoCV / MultiTaskElasticNetCV (multioutput):
  alphas=[0.2,0.6,1.0], cv=3, tol 1e-6 (f32) / 1e-8 (f64). ElasticNetCV l1_ratio=[0.45, 1.0 (f64) | 0.85 (f32)]
  covers both threshold branches (fitted ratio 1.0 -> 1e-5 L1 threshold, else mean |coef|); MultiTaskElasticNetCV
  l1_ratio [0.45,0.85] (f32) / [1.0] (f64) and still uses "mean" (`uses_l1_threshold()` False). Failed refit with
  bad y keeps coef_; refit alphas=[0.4] on 2 columns.
- Typed coefficients: `DenseFeatureImportance[LinearRegression, dtype, coefficient_dtype=..., coefficients=...]`
  (input dtype for multioutput, Float64 widened for vector); plus `Lasso(alpha=1e6)` with `l1_default` ->
  threshold_ 1e-5 and empty support.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32 rtol=atol 3e-4; Float64 1e-8, or 1e-7 for BayesianRidge and coordinate-descent CV models; LinearSVR
  1e-7 both dtypes (widened liblinear solve). Native vs LAPACK rounding. Masks, rankings, alphas_ for Lasso
  thresholds exact.

Native side: generated drivers (builds/<model>-importance-parity/{float32,float64}.mojo). Related checked-in
native tests: tests/feature_selection/test_linear_regression_importance.mojo,
tests/feature_selection/test_bayesian_ridge_importance.mojo, tests/feature_selection/test_ridge_cv_importance.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_linear_regression_importance.py`.
"""
