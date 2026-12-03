"""UNIMPLEMENTED parity test: tree/forest/boosting importance adapters inside SelectFromModel, RFE and RFECV.

Intent: `ForestImportance(...)` (dedicated) and generic `DenseFeatureImportance[Model, dtype, allow_nan=...]`
wrapping Moxie tree ensembles are composed with `SelectFromModel`, `RFE` and `RFECV` and checked against
`sklearn.feature_selection` wrapping the matching `sklearn.ensemble` / `sklearn.tree` estimator. Compared:
`get_support`, `transform(X)`, `estimator_.feature_importances_`, `len(estimators_)` (AdaBoost), `threshold_`,
`ranking_`, `predict`, `score` (weighted for RFE), `predict_proba`/`predict_log_proba`/`decision_function` and
`classes_` of the fitted estimator, and RFECV `cv_results_` (`n_features`, `split{0,1,2}_test_score`,
`split*_support`, `split*_ranking`). Plus native-only contracts (no sklearn counterpart) listed below.

Scenarios:
- Fixture: `RandomState(52)`, X normal (24, 4); X[:, 2] += 8*group, group = tile([0,1],12) (binary) or
  repeat([0,1,2],8) (multiclass: contiguous folds would drop a class, so this exercises stratified CV).
  Labels: string `["é","alpha"]`, int64 `[2**53+1, 2**53]` (class order 2**53 < 2**53+1), multiclass int64
  `[10,-1,4]`, regression y = 10*X[:,2] + 2*X[:,0]. AdaBoost int64 flips labels at rows 0,9,18 to force
  reweighting. sample_weight = linspace(1,2,24), passed natively as a backwards-strided view with nonzero offset.
- Models: `max_depth=2, random_state=11`; forests `max_features=1.0, n_estimators=5, bootstrap=False`;
  GradientBoosting `n_estimators=5`; AdaBoost `n_estimators=5, random_state=11` (default depth).
- Selectors: `SelectFromModel(importance_getter="feature_importances_")` (fit with sample_weight),
  `RFE(n_features_to_select=2)` (fit with sample_weight), `RFECV(cv=3)` (native `SequentialCV(3)`, n_jobs=2
  for boosting; unweighted).
- Dedicated `ForestImportance`: SFM/RandomForestClassifier/f32/string, RFE+RFECV/RandomForestClassifier/f32/string,
  RFE/ExtraTreesClassifier/f32/int64, RFE+RFECV/RandomForestRegressor/f64, SFM/ExtraTreesRegressor/f32.
- Generic adapter: RFE/DecisionTreeRegressor/f32, SFM/RandomForestClassifier/f32/string,
  RFE/ExtraTreesClassifier/f32/int64, RFECV/RandomForestClassifier/f32/string, RFECV/RandomForestRegressor/f64;
  GradientBoostingRegressor x {f32,f64} x {SFM,RFE,RFECV}; GradientBoostingClassifier x {f32/string,
  f64/multiclass} x {SFM,RFE,RFECV}; AdaBoostClassifier f32/int64 and AdaBoostRegressor f64 x {SFM,RFE,RFECV}.
- Native contracts: NotFittedError before fit (`predict`, `classes_`, `importances`); "requires y" when y is None;
  "unsupported importance_getter" for "coef_"; adapter trait conformance (Classifier/RegressorMixin, no
  ProbabilityPredictor for regressors, WeightedSupervisedEstimator + DecisionFunction for boosting); boosting
  importances are Float64 even for Float32 X; selector.estimator and clone stay unfitted; AdaBoost int64 class
  order exposed via `NumericClassifierClasses`.
- SFM extras: bad sample_weight shape raises "sample_weight.shape" and leaves estimator_ intact; NaN row passes
  through transform for forests but raises ValueError for boosting; `prefit=True` snapshot is independent
  (mutating importances / refitting with n_estimators=7, warm_start does not change prefit support or stage
  count; AdaBoost may stop early: 1 < stages <= 5); refit on a 2-column strided view gives n_features 2.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float values: forests/trees rtol 2e-6, atol 2e-7 (Float32 reductions); boosting rtol=atol=1e-12 (Float64
  importances/probabilities). Transformed Float32 X for boosting compared exactly after Float32 round-trip.
- Supports, rankings, labels, classes, counts: exact.

Native side: generated drivers only (builds/forest-importance-parity/*.mojo, built -O3, or -O1
--fp-mode=contract=off for boosting); no checked-in .mojo test covers these compositions.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_forest_importance.py`.
"""
