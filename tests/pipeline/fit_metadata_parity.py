"""UNIMPLEMENTED parity test: Pipeline fit/fit_transform metadata routing with an IsotonicRegression tail.

Intent: compare Moxie `Pipeline` fit-time `sample_weight` routing (shared, per-step aliases, declined,
prefix-only, terminal-only, nested pipelines) and `set_output` containers with sklearn `Pipeline`,
`StandardScaler` and `IsotonicRegression` under `enable_metadata_routing=True`. Checks predictions,
`fit_transform` training output, fitted scaler `mean_`, pandas output columns/dtype/index, and the error
contract (`UnsetMetadataPassedError` for unrequested weights, `TypeError` for unknown keys such as `typo=`).

Scenarios:
- dtypes Float32 and Float64; `X = arange(4).reshape(-1,1)`, `y = [0,4,2,8]`,
  `scale_weights = [1,1,1,5]`, `model_weights = [1,1,3,1]`
- flat `Pipeline([("scale", StandardScaler()), ("model", IsotonicRegression())])`:
  scaler requested `True` only -> passing `sample_weight` raises `UnsetMetadataPassedError` (fit and
  fit_transform); aliases `scale_weights` / `model_weights` (separate, separate_training, labeled pandas
  output with column `isotonicregression0`, dtype preserved, RangeIndex); shared (`True` on both);
  prefix_only (model `False`); declined (scaler `False`); empty (no metadata)
- terminal_only: `Pipeline([("identity", "passthrough"), ("model", IsotonicRegression() requesting
  sample_weight)])`
- nested `Pipeline([("outer", scaler), ("tail", Pipeline([("inner", scaler), ("model", isotonic)]))])`:
  unknown key `TypeError`, unrequested `UnsetMetadataPassedError`; shared weights (outer/inner means);
  separate aliases `outer_weights` / `inner_weights` (inner_weights = model_weights with [0]=4) with pandas
  output; empty; inner-only under a `passthrough` outer step
- isotonic prefix: `Pipeline([("prefix", IsotonicRegression()), ("terminal", IsotonicRegression())])`;
  prefix alias `prefix_weights`, a score-only alias passed to fit raises `TypeError`; predict, prefix
  transform, fit_transform (numpy and pandas), and prefix declined
- selected output (routing off): flat `set_output(transform="pandas").transform(query)` with
  query `[[2.5],[0.5],[1.5]]`; nested pandas `fit_transform`, `set_output(transform=None)` keeps pandas,
  `transform="default"` resets to ndarray

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32: atol 2e-6; Float64: atol 1e-12 (all outputs and means)

Native side: tests/pipeline/test_pipeline_fit_metadata.mojo (sections `float32`, `float64`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/fit_metadata_parity.py`.
"""
