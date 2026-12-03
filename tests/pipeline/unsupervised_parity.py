"""UNIMPLEMENTED parity test: dense unsupervised pipeline finals (clusterers, density, novelty) vs scikit-learn.

Intent: compare Moxie pipelines ending in `DBSCAN`, `KMeans`, `MiniBatchKMeans`, `BisectingKMeans`,
`FrozenEstimator(KMeans)`, `KernelDensity` and novelty `LocalOutlierFactor` with sklearn `Pipeline` /
`make_pipeline`. Checks labels, centers, distances, scaler means, density/outlier scores, clone
independence, refit, `is_clusterer` identity through a frozen final, and fit-time metadata routing of
`sample_weight` aliases and transform `copy` (incl. no mutation of a strided caller buffer). The old file had
a `--cluster-only` flag that skipped the density/novelty part.

Scenarios (X = 9 rows `[[-6,-3],[-5,-2],[-4,-3],[-3,-2],[3,3],[4,2],[5,3],[6,2],[0,9]]`,
query `[[-4,-2],[5,2],[0,18]]`):
- dbscan (Float32): `Pipeline([("transformer", StandardScaler()), ("estimator", DBSCAN(eps=0.55,
  min_samples=2))])` fit_predict, original after clone, clone with `estimator__eps=0.15` refit labels
- weighted dbscan (f32/f64, routing on): outer scaler `outer_weight` (row 8 = 20), inner nested scaler
  `inner_weight` (row 4 = 20); labels, both scaler means, unweighted refit labels (must differ)
- terminal dbscan: `Pipeline([("passthrough", "passthrough"), ("dbscan", DBSCAN(sample_weight=True))])`,
  strided weights zero except row 8 = 3: fit_predict and fit `labels_`; nested under scaler with
  `scale_weight` (row 0 = 2) and `cluster_weight` alias; unweighted refit
- copy dbscan: `FrozenEstimator(StandardScaler copy="scale_copy") -> DBSCAN` on a column view of a (9,3)
  buffer; `process_routing(nested, "fit_predict", scale_copy=False)`; direct `scale_copy=False` mutates its
  own input copy; nested with copy True/False (and y=zeros) same labels; caller buffer unchanged
- joint dbscan: weighted scaler + nested `FrozenEstimator(scaler, copy alias) -> DBSCAN(eps=0.25)`
  `cluster_weight`; fit labels, weighted mean, fit_predict with y and `scale_copy=True`, copy-only fit
- weighted kmeans / minibatch (`max_iter=10, random_state=42`) / bisecting (`init="random", random_state=42`),
  `n_clusters=2, n_init=1, init=[[-1,-1],[1,1]]` (bisecting: random init), f32/f64, strided weights all 1
  except row 8 = 30: direct terminal labels + centers; nested under StandardScaler with `cluster_weight`:
  fit centers, fit_predict labels + centers, fit_transform distances, unweighted refit labels + centers
  (must differ)
- kmeans (Float64): `StandardScaler -> Pipeline(StandardScaler -> KMeans(2, init, n_init=1))` fit_predict
  (y=zeros), predict, transform distances, clone fit_transform
- frozen final: `make_pipeline(StandardScaler(), FrozenEstimator(fitted inner pipeline))`: `is_clusterer`
  before/after fit, predict
- density: `StandardScaler -> KernelDensity(bandwidth=0.45)`: score_samples, score, clone with bandwidth 0.9,
  original
- novelty: `StandardScaler -> LocalOutlierFactor(n_neighbors=2, novelty=True)`: predict, decision_function,
  score_samples

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- labels, predictions, identity flags: exact
- DBSCAN scaler means: Float32 atol 2e-7, Float64 atol 1e-12
- weighted k-means centers/distances: Float32 atol 2e-6, Float64 atol 1e-12
- Float64 KMeans distances, KDE and LOF scores: atol 1e-12

Native side: tests/pipeline/test_pipeline_cluster.mojo (cluster cases) and
tests/pipeline/test_pipeline_density.mojo (`density`, `novelty`); fixtures in
tests/pipeline/unsupervised_fixtures.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/unsupervised_parity.py`.
"""
