"""UNIMPLEMENTED parity test: `IterativeImputer.fit` metadata routing to its estimator vs scikit-learn.

Intent: Moxie `IterativeImputer` must forward routed fit metadata unchanged (original 4-row weights, not the
observed-row subset) to its estimator and to nested `Pipeline` estimators, matching scikit-learn under
`enable_metadata_routing=True`: per-step seen rows and weight rows, fitted values, replay, routing errors
(unknown kwarg -> TypeError, wrong length -> ValueError, unrequested -> UnsetMetadataPassedError, request=False ->
TypeError), labeled output, and IterativeImputer as a step inside outer pipelines.

Scenarios:
- `RecordingRegressor` double: fit records len(X) and len(sample_weight), raises if weights are not the original
  shape (4,), predicts weight[0]+weight[-1] (or -1 without weights); predict supports return_std.
- X = 4x2 with X[1,1] = -99 (missing_values=-99), weights [5,1,1,8]; Float32 and Float64.
- direct: estimator=RecordingRegressor().set_fit_request(sample_weight="training_weights"), max_iter=2, tol=0,
  random_state=0, add_indicator=True: counts (n_iter_, len(sequence)), per step (feat_idx, seen_rows,
  weight_rows), fitted/replay pairs; named DataFrame ["age","size"] fit/replay; sample_weight=True request ->
  filled value 13; Float64 only: pandas output from int32 input -> float64 columns and names.
- nested: estimator=make_pipeline(StandardScaler(sample_weight="scaling_weights"), RecordingRegressor
  training_weights), skip_complete, max_iter=2: scaler mean_ per step; prefix-only weights -> fill -1, scaler
  mean 3.5; unweighted -> mean 3; unset scaler request -> UnsetMetadataPassedError.
- parent: make_pipeline(IterativeImputer(leaf or nested estimator), RecordingRegressor outer_weights): replay and
  predictions; refit with only outer_weights -> fill -1 and predict 30.
- terminal fit: Pipeline([("scale", StandardScaler(no mean/std, scaling_weights)), ("impute", imputer)]), direct
  and nested in an outer pipeline; TypeError leaves first step unfitted.
- terminal projections: imputer with sample_posterior=True, add_indicator=True, pandas output, max_iter=1;
  Pipeline.fit_transform and transform, shape (4,3); posterior training draw differs from replay draw.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- exact everywhere except terminal posterior projections: atol=1e-12, rtol=0 (native truncated-normal inverse
  CDF rounding).

Native side: tests/impute/iterative/integration/fit_metadata.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/impute/iterative/fit_metadata_parity.py`.
"""
