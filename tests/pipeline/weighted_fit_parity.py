"""UNIMPLEMENTED parity test: `step__sample_weight` fit-parameter routing (routing disabled) in pipelines.

Intent: compare Moxie pipeline fit with step-prefixed weights (`model__sample_weight`,
`tail__regressor__sample_weight`) against sklearn `Pipeline.fit(**fit_params)` with `StandardScaler` and
`DummyRegressor` (metadata routing off). Checks predictions, that the scaler stays unweighted, unweighted
refit, nested routing, and the error contract for invalid keys/lengths.

Scenarios:
- dtypes Float32 and Float64; y = `[0,2,4,6]`, X = y as a column, weights `[1,1,1,5]`
- `Pipeline([("scale", StandardScaler()), ("model", DummyRegressor())])` with `model__sample_weight`:
  predictions (weighted mean), scaler transform (unweighted); refit without weights
- nested `Pipeline([("copy", StandardScaler(with_mean=False, with_std=False)), ("tail",
  Pipeline([("scaler", StandardScaler()), ("regressor", DummyRegressor())]))])` with
  `tail__regressor__sample_weight=weights[::-1]`
- errors: wrong-length weights -> `ValueError` (flat and nested); unprefixed `sample_weight` -> `ValueError`;
  unknown step `tail__model__sample_weight` -> `KeyError`

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- predictions: exact
- scaler output: Float32 rtol=atol=2e-6, Float64 rtol=atol=1e-12

Native side: tests/pipeline/test_pipeline_weighted_fit.mojo (sections `float32`, `float64`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/weighted_fit_parity.py`.
"""
