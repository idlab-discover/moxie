"""UNIMPLEMENTED parity test: routed transform `copy` aliases through nested supervised pipelines at inference.

Intent: compare Moxie `Pipeline(Pipeline(scaler, scaler), Pipeline(scaler, LDA))` inference methods
(`predict`, `predict_proba`, `predict_log_proba`, `decision_function`, `transform`, `score`) with per-scaler
`copy` aliases against sklearn `make_pipeline` + `StandardScaler` + `LinearDiscriminantAnalysis` under
`enable_metadata_routing=True`, including `FrozenEstimator` wrappers and score `sample_weight`.

Scenarios:
- dtypes Float32 and Float64; X = `[[-4,0],[-3,1],[-2,0],[-2,2],[2,0],[3,1],[4,0],[4,2]]`,
  y = `[0,0,0,0,1,1,1,1]`; query `[[-0.5,1],[0,1],[0.5,1]]` (keeps logits away from Float32 probability
  saturation), targets `[0,1,0]`, weights `[1,2,3]`
- scalers request `copy` as `first_copy` / `second_copy` / `third_copy`; LDA `set_score_request(
  sample_weight=True)`; metadata `{first_copy: False, second_copy: True, third_copy: False}`
- exact: predictions, `score`, weighted `score`, `FrozenEstimator(FrozenEstimator(pipe)).score` with weights,
  frozen nested under an identity `StandardScaler(with_mean=False, with_std=False)` requesting
  `copy="outer_copy"` (sklearn `process_routing` on the parent raises `TypeError` "unexpected argument", so
  the expected value is the identity transform followed by the frozen score); query not mutated
- numeric: `predict_proba`, `predict_log_proba`, `decision_function`, `transform` projection (dtype preserved;
  align per-column LDA sign with the native projection before comparing)

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- labels and scores: exact
- arrays: Float32 atol 1e-5 (sklearn scaling and SVD round earlier), Float64 atol 1e-12

Native side: tests/pipeline/test_pipeline_nested_copy_inference.mojo (sections `float32`, `float64`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/nested_copy_inference_parity.py`.
"""
