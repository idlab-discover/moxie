"""UNIMPLEMENTED parity test: routed `sample_weight` to a terminal KernelDensity in a pipeline.

Intent: compare Moxie pipelines ending in `KernelDensity` fitted with routed sample weights against sklearn
`make_pipeline(StandardScaler(), KernelDensity(...))` under `enable_metadata_routing=True`. Checks weighted
`score_samples`, total `score`, clone, unweighted refit, nested pipelines with per-step weight aliases, and
the routing error contract.

Scenarios:
- dtypes Float32 and Float64; X = 9 rows `[[-6,-3],[-5,-2],[-4,-3],[-3,-2],[3,3],[4,2],[5,3],[6,2],[0,9]]`,
  query `[[-4,-2],[5,2],[0,18]]`, weights `1..9` as a strided view
- direct: `StandardScaler().set_fit_request(sample_weight=False) -> KernelDensity(bandwidth=0.45)`;
  unrequested weights raise `UnsetMetadataPassedError`; after `set_fit_request(sample_weight=True)` on KDE,
  wrong-length weights raise `ValueError`; weighted fit -> `score_samples(query)`, total `score(query)`
  (computed with routing off, since sklearn `Pipeline.score` injects sample_weight=None),
  `clone(...).fit(X, sample_weight=w)`, unweighted refit (must differ by > 0.01 from weighted)
- nested: `StandardScaler().set_fit_request(sample_weight="scale_weight") -> Pipeline(
  StandardScaler(with_mean=False) -> KernelDensity(0.45).set_fit_request(sample_weight="density_weight"))`,
  `scale_weight` all ones except row 8 = 5

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32: atol 5e-6; Float64: atol 1e-12 (log densities and totals)

Native side: tests/pipeline/test_pipeline_density_weights.mojo (sections `kde_f32`, `kde_f64`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/density_weights_parity.py`.
"""
