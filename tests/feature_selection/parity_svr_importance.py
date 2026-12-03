"""UNIMPLEMENTED parity test: linear-kernel SVR / NuSVR importance adapters in SFM, RFE and RFECV.

Intent: `SVRImportance[dt]` / `NuSVRImportance[dt]` wrapping Moxie `SVR(kernel="linear", C=0.7, tol=1e-8,
epsilon=0.04)` / `NuSVR(kernel="linear", C=0.7, tol=1e-8, nu=0.35)` inside `SelectFromModel` (getter "auto"),
`RFE(n_features_to_select=2, importance_getter="coef_")`, `RFECV(cv=3, importance_getter="coef_")` vs
`sklearn.feature_selection` around `sklearn.svm.SVR` / `NuSVR` (LIBSVM). Compares support, transform (input
dtype), estimator_ coef_ (Float64 and input-dtype views), threshold_, predict, score (weighted for SFM/RFE),
ranking_ and RFECV cv_results_.

Scenarios:
- Data: `default_rng(118)`, X uniform(-2, 2, (36, 4)); y (Float64) = 3.5x2 - 1.5x0 + 0.45x1 + 0.14x3 + N(0,0.08);
  weights linspace(0.5, 1.5). X, y, weights passed as reversed strided views with nonzero offset.
  Float32 and Float64 X; SFM/RFE weighted, RFECV unweighted.
- SFM extras: prefit support; "expects auto or coef_"; clone + set_params(C=1.2) does not leak; bad y shape
  raises ValueError and fit without y raises "requires y", both keep support; rbf-kernel adapter raises
  "only available when using a linear kernel" on get_support; refit on replacement y = 3x1 + noise (strided and
  contiguous inputs) matches the refit reference support, threshold_ and coef_.
- Native contracts: adapter is `RegressorMixin` and `WeightedSupervisedEstimator`; NotFittedError on template.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- rtol 3e-5, atol 3e-6 (SVM owner tolerances); support and ranking exact.

Native side: generated drivers only (builds/svr-importance-parity/<Model>-<Selector>-<dtype>.mojo, -O3
--fp-mode=contract=off). Shared its oracle loader with tests/feature_selection/parity_svc.py.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_svr_importance.py`.
"""
