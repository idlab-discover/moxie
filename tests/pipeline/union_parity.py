"""UNIMPLEMENTED parity test: dense FeatureUnion composition, dispatch and routing vs scikit-learn.

Intent: compare Moxie `FeatureUnion` with `sklearn.pipeline.FeatureUnion`: horizontal stacking with
`transformer_weights`, `passthrough` / `drop` members, fit vs fused `fit_transform` dispatch per member,
clone + `set_params`, degenerate shapes, strided views, non-finite values and weights, feature names, and
fit-time `sample_weight` routing into nested unions.

Scenarios:
- probe `Fallback(factor, kind)` (fit + transform; counts `fit_calls`, records `target_sum`; kind 1 = first
  column only, 2 = 1-D output, 3 = wrong row count, 4 = fit raises `ValueError`, 5 = zero-width output) and
  `Fused` (adds `fit_transform` returning output + 10, counts `fused_calls`)
- dtypes Float32 and Float64; five shapes: (3,1), (0,2), (1,0), (3,4), (3,5) with
  `X = arange(rows*cols).reshape - 3`, `y = 1..rows`
- `FeatureUnion([("a", Fallback(2)), ("b", Fused(3, kind=1)), ("raw", "passthrough"), ("drop", "drop")],
  transformer_weights={"a": 0.1, "b": -2.0, "raw": 0.0})`: fit_transform (fused), transform, fit then
  transform, `clone(...).set_params(a__factor=-4).fit_transform`; state per shape: a.fit_calls,
  b.fit_calls, b.fused_calls, a.target_sum, clone reports unfitted
- strided view `arange(1,13).reshape(3,4)[2:0:-1, ::2]`: two passthroughs, single passthrough, all-drop
  union (sklearn returns Float64; Moxie keeps the input dtype - documented adaptation, compare after cast)
- non-finite: NaN/Inf in the backing array with weights `{raw: 0, again: -1.5}`; weights `{raw: inf,
  again: nan}` (RuntimeWarnings ignored; compare with `equal_nan=True`)
- `get_feature_names_out()` of the two-passthrough union after fit
- routing (on): `FeatureUnion([("first", StandardScaler(with_std=False) "first_weight"), ("inner",
  FeatureUnion([("second", StandardScaler(with_std=False))]))])`, X = `[[2],[6]]`; unknown key ->
  `TypeError`; unrequested `sample_weight` -> `UnsetMetadataPassedError` and union stays unfitted; with
  `second_weight` alias: both weights, then first only

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- shapes, dispatch counters and names: exact
- values: Float32 rtol=atol=2e-6, Float64 rtol=atol=1e-12

Native side: tests/pipeline/union_parity_driver.mojo (emits `matrix <name> <bits> <rows> <cols>` blocks,
`state`, `name` lines); fixtures in tests/pipeline/union_fixtures.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/union_parity.py`.
"""
