"""UNIMPLEMENTED parity test: implicit (default LinearSVC) calibration with routed fit weights.

Intent: `CalibratedClassifierCV(cv=2)` with no explicit estimator (implicit `LinearSVC` base) vs sklearn,
directly and as the last step of a `StandardScaler` pipeline, with weights routed via metadata routing or
passed as `calibratedclassifiercv__sample_weight` with routing off. Checks classes, exact predictions and
`predict_proba` agreement.

Scenarios:
- data: 24 rows, `labels = rows % 2`, `X = column_stack((2*labels + rows%7, rows%5))`, `y = 5*labels - 7`
  (classes [-7, -2]), `weights = 1 + (rows*5)%11`, `scale_weights = 1 + (rows*2)%7`
- Float32 pooled direct fit: `CalibratedClassifierCV(cv=2, ensemble=False).fit(X32, y, sample_weight=weights)`
  (routing on)
- Float64 ensemble Pipeline: `StandardScaler().set_fit_request(sample_weight="scale_weight")` +
  calibrator `set_fit_request(sample_weight=True)` (routing on)
- Float64 Pipeline with direct final-step weights: routing off, `calibratedclassifiercv__sample_weight`

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes and predictions exact; probabilities atol=1e-7, rtol=0

Native side: tests/calibration/test_default_fit_routing.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/calibration/default_fit_parity.py`.
"""
