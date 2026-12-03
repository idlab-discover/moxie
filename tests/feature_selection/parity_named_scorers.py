"""UNIMPLEMENTED parity test: named `scoring=` strings in RFECV and SequentialFeatureSelector.

Intent: Moxie `RFECV[DenseSupervisedCV[Model, dt, NamedScorer[Model, dt]]]` and `SequentialFeatureSelector`
with `scoring="<name>"` vs `sklearn.feature_selection.RFECV(cv=3, scoring=...)` /
`SequentialFeatureSelector(cv=3, scoring=...)`. Checks support_, ranking_, cv_results_ (n_features exact,
split/mean/std test scores), score with and without sample_weight (sklearn: `get_scorer(metric)(estimator_,
transform(X), y, sample_weight=w)`), and that clone + set_params(get_params()) / `get_scorer` reproduce the fit.

Scenarios:
- Data: `default_rng(551)`, X normal (36, 5); y = 2.5x3 - x0 + 0.4x4 + 0.7*noise; weights linspace(0.5, 1.5).
- Classifier: Float64, `RidgeClassifierImportance(RidgeClassifier(alpha=0.7))`, y = (y>0) int64,
  scoring "roc_auc", SFS n_features_to_select=3; sanity: named-scorer SFS support differs from default-scorer SFS.
- Regressor: Float32, `LassoImportance(Lasso(alpha=0.03, tol=1e-6))`, scoring "neg_mean_squared_error", SFS 2.
- Native n_jobs=2 for both selectors.
- Error contracts: "unknown scorer" for "invalid"; "requires predict_proba" for "neg_log_loss" on
  RidgeClassifier; RFECV without scoring on a NamedScorer CV raises "requires an explicit scorer".

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- roc_auc (Float64, no tied responses): 1e-14; Float32 Lasso: rtol=atol 2e-5 (CD stopping point).
  Supports, rankings, n_features exact.

Native side: generated drivers only (builds/named-selector-scorer-parity/{roc_auc,neg_mean_squared_error}.mojo).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_named_scorers.py`.
"""
