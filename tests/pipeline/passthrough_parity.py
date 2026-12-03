"""UNIMPLEMENTED parity test: typed identity (`passthrough` / `None`) steps in pipelines.

Intent: compare Moxie pipelines with identity steps against sklearn `Pipeline` using `None` / `"passthrough"`
steps, `DummyRegressor` and `StandardScaler`. Checks predictions, transforms, inverse transforms, clone/refit,
fitted-state reporting (`__sklearn_is_fitted__`) and feature names.

Scenarios:
- dtypes Float32 and Float64; X = `[[0],[2]]`, y = `[0,8]`
- `Pipeline([("passthrough", None), ("dummyregressor", DummyRegressor())])` predict
- prefix `Pipeline([("passthrough", "passthrough"), ("standardscaler", StandardScaler())])` fit_transform
  and `get_feature_names_out()`
- tail `Pipeline([("standardscaler", ...), ("passthrough", "passthrough")])`: unfitted before fit, fitted
  after; fit_transform; `inverse_transform`; `get_feature_names_out(["height"])`; `clone` is unfitted, refit
  on `X + 4` then `transform(X)`; nested `Pipeline([("passthrough", "passthrough"), ("tail", fresh)])`
- all-identity `Pipeline([("first", "passthrough"), ("last", "passthrough")])`: reports fitted,
  `get_feature_names_out()` is None, `transform(X)` returns X

Tolerances:
- exact (values and feature names)

Native side: tests/pipeline/test_pipeline_passthrough.mojo (one line per dtype: values then two names)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/passthrough_parity.py`.
"""
