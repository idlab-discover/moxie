"""UNIMPLEMENTED parity test: independent calibration and base fit-weight streams with native-label calibration.

Intent: check Moxie `CalibratedClassifierCV(GaussianNB, cv=2)` with Int64 and UTF-8 labels against sklearn
under `enable_metadata_routing=True`, where the base requests `sample_weight="training_weight"` and the
calibrator consumes `sample_weight` directly: `classes_`, `predict` and positive-class `predict_proba` on the
training rows.

Scenarios (data: 24 rows, codes = r%2, X = [2*codes + r%7, r%5]; training = 1 + (3r)%8,
calibration = 1 + (5r)%11):
- Int64 labels [2**53, 2**53+1] with Float64 features
- UTF-8 labels ["ant", "zèbre"] with Float32 features (the wrapper widens Float32 to Float64 before fitting
  the base)
- weight cases: (calibration, training), (None, training), (calibration, None)

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions: exact
- probabilities: atol 4e-8, rtol 0

Native side: tests/naive_bayes/calibration/test_typed_fit_routing.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/naive_bayes/calibration/typed_fit_parity.py`.
"""
