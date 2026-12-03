"""UNIMPLEMENTED parity test: Pipeline fit metadata routing into calibrated GaussianNB with typed labels.

Intent: check Moxie routing of separate scaler, calibration and base-classifier fit weights through a
`Pipeline`
ending in `CalibratedClassifierCV(GaussianNB, cv=2)` against sklearn under `enable_metadata_routing=True`:
`classes_`, `predict` and positive-class `predict_proba`, plus the routing error contracts.

Scenarios (data: 24 rows, codes = r%2, X = [2*codes + r%7, r%5]; scale_weight = 1 + (2r)%7,
training_weight = 1 + (3r)%8, calibration_weight = 1 + (5r)%11):
- Int64 labels [2**53, 2**53+1]: `make_pipeline(StandardScaler(sample_weight="scale_weight"), cal)` with base
  request "training_weight" and calibrator request "calibration_weight" (three independent aliases)
- UTF-8 labels ["ant", "zèbre"]: nested `make_pipeline("passthrough", make_pipeline(scaler, cal))`, base and
  calibrator both request `sample_weight=True` (one shared weight)
- Float64 labels [0.0, 1.0]: `make_pipeline("passthrough", cal)`, base-only routing ("training_weight"),
  calibrator request left unset (None)
- errors: calibrator request `sample_weight=False` with only training_weight -> TypeError "unexpected argument
  .*sample_weight" (sklearn inserts sample_weight=None in its inner routing call); base True + calibrator
  alias "calibration_weight" with both sample_weight and calibration_weight -> ValueError "conflict on
  sample_weight" from `process_routing`

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions: exact
- probabilities: atol 4e-8, rtol 0

Native side: tests/naive_bayes/calibration/test_pipeline_fit_routing.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/naive_bayes/calibration/pipeline_fit_parity.py`.
"""
