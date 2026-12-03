"""UNIMPLEMENTED parity test: grouped calibration CV, directly and inside (nested, weighted) pipelines.

Intent: `CalibratedClassifierCV` with `GroupKFold` / `StratifiedGroupKFold` folds and routed `groups` and
weights, alone and as the final step of `make_pipeline` chains (incl. nested pipelines and a
`TargetEncoder` -> `StandardScaler` -> `PLSRegression` prefix), compared on `predict_proba` with
scikit-learn under `enable_metadata_routing=True` (pooled numeric cases with routing off).

Scenarios:
- data: 24 rows, `label = row % 2`, `X = column_stack((((row*17)%29 + 5*label)/8, ((row*11)%19 + 3*label)/4))`,
  `groups = 2**53 + row//4`, `weight = 1 + row%5`, `training_weight = 1 + row%7`
- float: GaussianNB(fit request "training_weight"), `GroupKFold(3, shuffle=True, random_state=17)`,
  sample_weight + training_weight
- string: labels "ant"/"zebra", `method="temperature"`, `GroupKFold(3)`, string groups `(row//4).astype(str)`,
  GaussianNB requests sample_weight=True
- numeric: labels `2**53 + label`, precomputed `StratifiedGroupKFold(3)` folds, `method="isotonic"`,
  `ensemble=False`, sample_weight (pooled path passes only estimator metadata to cross_val_predict)
- nested_float: `make_pipeline(StandardScaler(with_mean=False, with_std=False), make_pipeline(StandardScaler(),
  CalibratedClassifierCV(...)))` with groups only
- pipeline_numeric / pipeline_string: StandardScaler + calibrator (isotonic pooled / temperature)
- weighted_nested_float, weighted_pipeline_numeric, weighted_pipeline_string: same with per-step aliases
  (`scaler_weight`, `calibration_weight`, `training_weight`, or `sample_weight=False` opt-outs)
- grouped_weighted_prefix: string-encoded 2-column X, `TargetEncoder(cv=GroupKFold(3) requesting groups,
  smooth=1.0)` -> `make_pipeline(StandardScaler(scaler_weight), PLSRegression(n_components=1, scale=False)`
  using only the X scores of `fit_transform`) -> calibrator as in float, wrapped in
  `make_pipeline("passthrough", prefix)`

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- float / nested / weighted float / grouped prefix: atol=1e-7; numeric (isotonic): atol=2e-12;
  string (temperature): atol=2e-7; all rtol=0

Native side: tests/calibration/test_grouped_cv.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/calibration/check_grouped_cv.py`.
"""
