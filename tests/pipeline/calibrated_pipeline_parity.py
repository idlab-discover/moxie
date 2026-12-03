"""UNIMPLEMENTED parity test: sigmoid calibration of whole pipelines vs scikit-learn.

Intent: compare Moxie `CalibratedClassifierCV` wrapping a `StandardScaler -> SVC` pipeline (and a frozen
pipeline) with `sklearn.calibration.CalibratedClassifierCV`, `sklearn.frozen.FrozenEstimator`,
`sklearn.pipeline.make_pipeline`, `StandardScaler`, `SVC`. Checks per-fold fitted scaler means, calibrated
probabilities, predictions, refit classes, and score metadata routing of a weight alias through the
pipeline.

Scenarios:
- binary data: `i=arange(36)`, `label=i%2`, `X=[1.5*label + (7i)%11/4, (5i)%13/2 - label]`,
  `y = 9 if label==0 else -3` (float64 labels); query `i=arange(8)`, `[i/2, (7i)%9/2]`
- `ensemble=True` with `SVC(tol=1e-8, decision_function_shape="ovr")`, and `ensemble=False` (pooled) with
  `decision_function_shape="ovo"`; `cv=3`; then refit on `y + 2` and compare `classes_`
- routed score (metadata routing on): `make_pipeline(StandardScaler(), CalibratedClassifierCV(cv=3,
  ensemble=False).set_score_request(sample_weight="evaluation_weight"))`; predictions exact;
  sklearn `Pipeline.score` raises `TypeError` mentioning `sample_weight` (it injects sample_weight=None)
  so the expected value is obtained via `process_routing(pipe, "score", evaluation_weight=w)` and
  weighted accuracy with the resolved weights; native labels/weights come from the driver
- frozen multiclass: 3 classes, `i` in [0,45) train / [45,75) calibration / [75,87) query,
  `X=[8*label + i%11, 3*label + (i*i)%17]/4`, labels `2**53 + label` (exact Int64 label round-trip);
  base = `make_pipeline(StandardScaler(), StandardScaler(), SVC(tol=1e-8))`, then
  `CalibratedClassifierCV(FrozenEstimator(base), cv=3)`; classes, predictions, accuracy, probabilities
- negative contrast: sklearn accepts a three-class OVO `SVC` response in calibration
  (`predict_proba` shape (n, 3)); Moxie rejects that ambiguous case

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- predictions, classes, routed predictions: exact; scaler means: atol 1e-14
- binary probabilities: atol 1e-7; routed weighted accuracy: atol 2e-12
- frozen multiclass probabilities: atol 2e-7 (OVR SVC scores + three sigmoid solves + row normalization)

Native side: tests/pipeline/test_calibrated_pipeline.mojo (sections ensemble, pooled, routed_score,
frozen_multiclass)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/calibrated_pipeline_parity.py`.
"""
