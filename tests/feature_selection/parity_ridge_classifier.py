"""UNIMPLEMENTED parity test: RidgeClassifier / RidgeClassifierCV importance adapters in SFM, RFE and RFECV.

Intent: `RidgeClassifierImportance` / `RidgeClassifierCVImportance` wrapping Moxie `RidgeClassifier` /
`RidgeClassifierCV` inside `SelectFromModel`, `RFE(n_features_to_select=2)`, `RFECV(cv=3)` (native
`SequentialCV(3)`) vs `sklearn.feature_selection` around `sklearn.linear_model.RidgeClassifier[CV]`. Compares
support, transform, estimator_ classes_, coef_, alpha_ (CV), threshold_, ranking_, predict labels,
decision_function, score (weighted for SFM/RFE) and RFECV cv_results_.

Scenarios:
- Data: `default_rng(842)`, groups = permutation(tile(arange(n_classes), 10)); X = N(0, 0.55, (n, 5));
  X[:,0] += 2*groups, X[:,2] += 1.5*(groups==1), X[:,4] -= 0.75*(groups>=1); y = 2**53 + groups (int64);
  multilabel y = column_stack(groups==0, groups>=1, groups==2). weights linspace(0.5, 2); importance_getter
  "auto" for binary, "coef_" otherwise. SFM/RFE weighted, RFECV unweighted.
- RidgeClassifier(alpha=0.5, solver="cholesky"): Float32 binary, Float64 3-class, Float64 multilabel (3 cols).
- RidgeClassifierCV: Float32 binary with default (GCV) cv=None, Float64 3-class with cv=3.
- Native contracts (CV): adapter is `DecisionFunction` but not `ProbabilityPredictor`; NotFittedError;
  "requires y"; "expects auto or coef_"; estimator/clone stay unfitted; SFM fitted snapshot refit with
  alphas=0.5 on a 2-column strided view gives alpha_ 0.5 / n_features 2 without touching the selector's
  estimator_ (still 5 features, original alpha_).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32 rtol=atol 3e-4; Float64 1e-8 (reference factorizes in the feature dtype; native widens and uses
  different ridge factorizations). Supports, rankings, labels, classes, alpha_, n_features exact.

Native side: generated drivers only (builds/ridge-classifier-parity/, builds/ridge-classifier-cv-importance-parity/
<Selector>-<dtype>-<target>.mojo). Related checked-in native test:
tests/feature_selection/test_ridge_classifier_importance.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_ridge_classifier.py`.
"""
