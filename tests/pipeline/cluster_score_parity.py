"""UNIMPLEMENTED parity test: direct, nested and frozen cluster-pipeline `score` with metadata routing.

Intent: compare Moxie `Pipeline.score` ending in a clusterer (`KMeans`, `MiniBatchKMeans`, `BisectingKMeans`,
frozen `KMeans`) or `KernelDensity` with sklearn `make_pipeline(...).score`, both unweighted and with
`sample_weight`, and check the metadata-routing contract (request aliases, transform `copy` requests, errors
for unrequested metadata) against `sklearn.utils.metadata_routing.process_routing`.

Scenarios:
- dtypes Float32 and Float64; `X = [[2,-2]]*4 + [[6,4]]*4`, query `[[3,-2],[4,4],[8,7]]`,
  weights `[1,2,4]` taken as a strided view (`[-1,1,-1,2,-1,4][1::2]`), `init = [[-1,-1],[1,1]]`
- kmeans: `StandardScaler -> KMeans(2, init=init, n_init=1)`; plain and weighted score; with routing on,
  unrequested `sample_weight` raises `UnsetMetadataPassedError`; with `set_score_request(sample_weight=True)`
  and scaler `set_transform_request(copy=True)` the routed score with `copy=False`; after
  `sample_weight=False`, passing it raises `TypeError`
- minibatch: `StandardScaler(with_std=False) -> Pipeline(StandardScaler(with_mean=False) ->
  MiniBatchKMeans(2, init=init, n_init=1, random_state=42))`; score alias `validation_weight`, copy aliases
  `outer_copy=True` / `inner_copy=False`
- bisecting: `StandardScaler(with_std=False) -> StandardScaler(with_mean=False) ->
  BisectingKMeans(2, random_state=42)`; alias `validation_weight`
- for alias cases sklearn `Pipeline.score` raises `TypeError` ("sample_weight", it injects sample_weight=None);
  expected values come from walking `process_routing(pipe, "score", **md)` step by step
- frozen: `StandardScaler -> FrozenEstimator(FrozenEstimator(KMeans fitted on scaled X))`; ordinary score,
  routed score (`validation_weight`, `scale_copy=False`), whole frozen pipeline, and nested under an
  identity `StandardScaler(with_mean=False, with_std=False)` with `copy="outer_copy"`; sklearn
  `process_routing` on the parent with `scale_copy`/`outer_copy` raises `TypeError` "unexpected argument"
- density_copy: `StandardScaler(with_std=False) -> Pipeline(StandardScaler(with_mean=False)
  .set_transform_request(copy="inner_copy") -> KernelDensity(bandwidth=0.5))` fit on `ones((4,1))`,
  query `full((2,1), 3.0)`, routed `inner_copy=False`

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32: atol 1e-5 (scaling and reduction round differently); Float64: atol 1e-12
- density_copy: atol 1e-12

Native side: tests/pipeline/test_pipeline_cluster_score.mojo (sections `{kmeans,minibatch,bisecting}[_routed]
_{f32,f64}`, `frozen_kmeans_{f32,f64}`, `density_copy`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/cluster_score_parity.py`.
"""
