"""UNIMPLEMENTED parity test: linear-kernel SVC / NuSVC importance adapters in SFM, RFE and RFECV.

Intent: `SVCImportance[Label, dt]`, `NuSVCImportance[Label, dt]` and a typed generic
`DenseFeatureImportance[SVC[...], dt, coefficients=...]` wrapping Moxie `SVC`/`NuSVC(kernel="linear",
probability=True, tol=1e-7, random_state=11)` inside `SelectFromModel` (getter "auto"), `RFE(importance_getter=
"coef_")` and `RFECV(cv=3, importance_getter="coef_")` vs `sklearn.feature_selection` around `sklearn.svm.SVC` /
`NuSVC` (LIBSVM). Compares support, transform, classes_, coef_ (input dtype and Float64), predict,
decision_function, predict_proba, predict_log_proba (Platt calibration, Float64), score (weighted for SFM/RFE),
threshold_, ranking_, classes_ on the selector, and RFECV cv_results_.

Scenarios:
- Data: `default_rng(118)`, groups = permutation(tile(arange(n_labels), 12)); X = N(0, 0.22, (n, 4)),
  X[:,2] += 2.7*groups, X[:,0] += 1.2*(groups!=0); weights linspace(0.5,1.5). X and weights passed as reversed
  strided views with nonzero offset; y as `List[Label]`.
- SVC(C=0.7): Float64 int64 labels [2**53+1, 2**53]; Float32 string labels ["é","alpha","z"].
- Near-tie regression (Float32, SVC C=0.0045, labels [1,2]): X = tile([[-1,-1],[nextafter(1f,2f),1]],6),
  RFE n_features_to_select=1; coef_[0] > coef_[1] in Float64 but equal in Float32, so support must be
  [True, False] (selection must use Float64 coefficients, no early cast).
- NuSVC(nu=0.3): Float64 int64 labels, Float32 and Float64 string labels; classes_ returns a copy; clone +
  set_params(nu=0.4) does not leak; fit with empty y raises "inconsistent numbers of samples" and keeps classes_.
- Typed generic adapter: Float64 int64 labels only.
- Native contracts: `ProbabilityAvailability` / `ClassifierClasses` conformance; has_predict_proba tracks the
  fitted (not template) estimator; replacing the template with probability=False and refitting gives
  "probability=True" error on predict_proba; NotFittedError for get_classes; rbf kernel adapter (NuSVC/typed)
  has no predict_proba and raises "only available when using a linear kernel" for importances.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- rtol 3e-5, atol 3e-6 (SVM owner tolerances for solver + probability calibration); support, ranking, labels,
  classes exact.

Native side: generated drivers only (builds/svc-importance-parity/[nu-|typed-]<Selector>-<dtype>[-string|
-near-tie].mojo, -O3 --fp-mode=contract=off). Related checked-in native tests:
tests/feature_selection/test_svc_importance.mojo, tests/feature_selection/test_svc_consumer.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_svc.py`.
"""
