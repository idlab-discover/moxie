"""UNIMPLEMENTED parity test: grouped, metadata-routed `OneVsOneClassifier` over calibrated GaussianNB.

Intent: check that Moxie's typed OvO wrapping `CalibratedNumericClassifierCV(GaussianNB, cv=GroupKFold(3))`
routes `groups` and aliased sample weights like sklearn
`OneVsOneClassifier(CalibratedClassifierCV(GaussianNB(), cv=GroupKFold(3)))` under
`config_context(enable_metadata_routing=True)`. Compared: `classes_` (== [-4, 3, 10]), `predict`,
`decision_function`, and per-pair `predict_proba` of each fitted pairwise calibrator.

Scenarios:
- data: 36 rows, label = row % 3, X = [((r*17)%29 + 11*label)/8, ((r*11)%19 + 9*((label+1)%3))/4],
  y = 7*label - 4, groups = row // 6
- base `GaussianNB().set_fit_request(sample_weight="training_weight")`, calibrator
  `.set_fit_request(sample_weight="calibration_weight")`; training_weight = 1 + r%7, calibration_weight =
  1 + r%5
- "groups": groups only; "joint": groups + both weights (also checks every pair's probabilities over all 36
  rows)
- "pipeline": `make_pipeline(StandardScaler().set_fit_request(sample_weight="scaler_weight"), ovo)` with
  scaler_weight = training_weight

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions: exact
- decision values and pair probabilities: atol 1e-7, rtol 0 (calibration optimizers stop at slightly different
  parameter values)

Native side: tests/multiclass/test_ovo_grouped_fit.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/multiclass/ovo_grouped_fit_parity.py`.
"""
