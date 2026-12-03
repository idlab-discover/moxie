"""UNIMPLEMENTED parity test: routed transform `copy` in optional-target KMeans `predict` pipelines.

Intent: compare Moxie `Pipeline.predict` ending in `KMeans` with routed scaler `copy` metadata (direct and
nested) against sklearn `make_pipeline(StandardScaler(), KMeans(...))` under `enable_metadata_routing=True`.
Checks exact cluster labels, that the caller's query is not mutated, and the routing error contract.

Scenarios:
- dtypes Float32 and Float64; X = 9 rows `[[-6,-3],[-5,-2],[-4,-3],[-3,-2],[3,3],[4,2],[5,3],[6,2],[0,9]]`,
  query `[[-4,-2],[5,2],[0,18]]`, `KMeans(n_clusters=2, init=[[-1,-1],[1,1]], n_init=1)`
- direct: scaler `set_transform_request(copy="inner_copy")`, `predict(q, inner_copy=False)`
- nested: `make_pipeline(StandardScaler().set_transform_request(copy=True), direct)`,
  `predict(q, copy=True, inner_copy=False)`
- `query_after` equals query (Moxie borrows the query)
- unknown key -> `TypeError`; outer request reset to `None`, `copy=False` -> `UnsetMetadataPassedError`

Tolerances:
- exact

Native side: tests/pipeline/test_pipeline_optional_predict.mojo (sections `float32`, `float64`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/optional_predict_parity.py`.
"""
