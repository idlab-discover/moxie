"""UNIMPLEMENTED parity test: outlier-detector pipelines (LocalOutlierFactor, OneClassSVM) vs scikit-learn.

Intent: compare Moxie pipelines ending in `LocalOutlierFactor` / `OneClassSVM` with sklearn `make_pipeline`.
Checks `fit_predict` training labels, refit via `set_params`, `negative_outlier_factor_`, the novelty-mode
capability surface, routed transform `copy` in `decision_function`, and nested OneClassSVM labels.

Scenarios:
- X = 9 rows `[[-6,-3],[-5,-2],[-4,-3],[-3,-2],[3,3],[4,2],[5,3],[6,2],[0,9]]`, query `[[-4,-2],[5,2],[0,18]]`
- LOF (Float32 and Float64): `StandardScaler -> LocalOutlierFactor(n_neighbors=2)` `fit_predict`; clone with
  `n_neighbors=4, contamination=0.35` `fit_predict(X, zeros)` and again on the same instance;
  `negative_outlier_factor_`; with `novelty=True` the pipeline has no `fit_predict` and the unfitted scaler
  has no `n_features_in_`
- LOF novelty routing (routing on): `StandardScaler().set_transform_request(copy="inner_copy") ->
  LocalOutlierFactor(n_neighbors=2, novelty=True)`, direct and nested under another scaler,
  `decision_function(q, inner_copy=False)` and with no metadata; unknown key -> `TypeError`; inner request
  reset to `None` + `copy=False` -> `UnsetMetadataPassedError`; query not mutated
- OneClassSVM (Float64): `StandardScaler -> Pipeline(StandardScaler -> OneClassSVM(nu=0.6))` `fit_predict(X)`
  and `predict(query)`

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- labels: exact
- LOF scores and decision values: Float32 atol 2e-6, Float64 atol 1e-12

Native side: tests/pipeline/test_pipeline_outliers.mojo (sections `lof32`, `lof64`, `lof_decision32`,
`lof_decision64`, `one_class_svm`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/outlier_parity.py`.
"""
