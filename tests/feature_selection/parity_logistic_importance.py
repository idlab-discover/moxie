"""UNIMPLEMENTED parity test: logistic-regression importance adapters in SelectFromModel, RFE and RFECV.

Intent: `LogisticRegressionImportance` / `LogisticRegressionCVImportance` wrapping Moxie `LogisticRegression` /
`LogisticRegressionCV` inside `SelectFromModel`, `RFE(n_features_to_select=2)`, `RFECV(cv=3)` (native
`SequentialCV(3)`) vs `sklearn.feature_selection` around `sklearn.linear_model.LogisticRegression[CV]`.
Compares support, transform, estimator_ classes_ and coef_, threshold_, ranking_, predict labels,
decision_function / predict_proba / predict_log_proba, score (weighted for SFM/RFE), and RFECV cv_results_.

Scenarios:
- Data: `default_rng(842)`, groups = permutation(tile(arange(n_classes), 10)); X = N(0, 0.55, (n, 5));
  X[:,0] += 2*groups, X[:,2] += 1.5*(groups==1), X[:,4] -= (1.5 if l1 else 0.75)*(groups>=1);
  y = 2**53 + groups (exact int64 labels); weights linspace(0.5, 2). importance_getter "auto" for binary,
  "coef_" for multiclass. SFM/RFE weighted, RFECV unweighted.
- LogisticRegression(C=0.5, tol=1e-9, max_iter=500): Float32 binary newton-cholesky; Float64 3-class lbfgs.
- LogisticRegressionCV(Cs=[0.5,1.0], cv=2, l1_ratios=[r], scoring="accuracy", tol=1e-7, max_iter=500,
  use_legacy_attributes=False): Float32 3-class newton-cholesky (r=0); Float64 binary newton-cd with L1 (r=1).
  For L1 SFM, sklearn computes threshold_ from the constructor template (mean) but the mask from the fitted
  L1 model (1e-5); assert the two masks differ and check `uses_l1_threshold()`; prefit SFM support and
  threshold_ after prefit.fit(X).
- Native: selector.estimator stays unfitted.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32 rtol=atol 1e-5; Float64 1e-6 (independent solver termination, Float32 rounding). Supports,
  rankings, labels, classes, n_features exact.

Native side: generated drivers only (builds/logistic-importance-parity/, builds/logistic-cv-importance/
<Selector>-<dtype>.mojo). Related checked-in native test: tests/feature_selection/test_logistic_importance.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_logistic_importance.py`.
"""
