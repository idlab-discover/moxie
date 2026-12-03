# Nearest neighbors (`moxie.neighbors`, mirrors `sklearn.neighbors`)

`moxie.neighbors` implements dense, pure-Mojo nearest-neighbor queries,
KNN and radius classification/regression, LocalOutlierFactor, KernelDensity,
NearestCentroid, NeighborhoodComponentsAnalysis, and the KDTree/BallTree
spatial indexes. Features are rank-two NuMojo `NDArray[DType.float32]` or
`NDArray[DType.float64]` (the estimator's first type parameter, default
Float64), samples in rows. Sparse storage and every graph-returning API are not
implemented.

## Public API

| Name | Status | Key notes |
| --- | --- | --- |
| `NearestNeighbors` | partial | `fit`, `kneighbors`, `radius_neighbors`; brute/KDTree/BallTree backends, precomputed distances, native callable metrics. No `kneighbors_graph`/`radius_neighbors_graph`. |
| `KNeighborsClassifier` | partial | `fit`, `predict`, `predict_proba`, `score`, queries. Int64/floating/`StringTarget` labels. No graph method. |
| `KNeighborsRegressor` | partial | `fit`, `predict`, `score` (R²), single/multi-output. No graph method. |
| `RadiusNeighborsClassifier` | partial | `fit`, `predict`, `predict_proba`, `score`; per-output `outlier_label` or `outlier_most_frequent=True`. No graph method. |
| `RadiusNeighborsRegressor` | partial | `fit`, `predict` (NaN for empty neighborhoods), `score`. No graph method. |
| `LocalOutlierFactor` | partial | Outlier mode `fit_predict`; novelty-gated `predict`/`decision_function`/`score_samples`; `kneighbors`. No `kneighbors_graph`. |
| `KernelDensity` | partial | Six kernels, both trees, numeric or Scott/Silverman bandwidth, weighted fit, `score_samples`, `score`, Gaussian/tophat `sample`. |
| `NearestCentroid` | partial | Euclidean/Manhattan, shrinkage, priors; Euclidean-only `decision_function`/`predict_proba`/`predict_log_proba`. |
| `NeighborhoodComponentsAnalysis` | implemented (dense) | All initializers, warm start, native callbacks, `get_feature_names_out`. No `set_output`. |
| `KDTree` | partial | `query` (single/dual tree), `query_radius`, `kernel_density`, `two_point_correlation`, `get_arrays`, counters. |
| `BallTree` | partial | Same methods as KDTree, wider metric set, native callable metrics. |
| `VALID_METRICS` | implemented (adapted) | Read-only registry keyed by `"brute"`, `"kd_tree"`, `"ball_tree"`; indexing returns an owned `List[String]`. |
| `VALID_METRICS_SPARSE` | not implemented | Needs sparse storage. |
| `KNeighborsTransformer` | not implemented | Needs CSR graph output. |
| `RadiusNeighborsTransformer` | not implemented | Needs CSR graph output. |
| `kneighbors_graph` | not implemented | Needs CSR graph output. |
| `radius_neighbors_graph` | not implemented | Needs CSR graph output. |
| `sort_graph_by_row_values` | not implemented | Needs CSR. |

Native helper exports: `NeighborParams`, `NCAParams`, `NCACallback`,
`NoNCACallback`, `NeighborWeights`, `BuiltinWeights`, `DenseMetric`,
`TopKResult`, `RadiusResult`, and the capability traits `KNeighborsQuery`,
`RadiusNeighborsQuery`, `KNeighborsClassifierAPI`, `KNeighborsRegressorAPI`,
`RadiusNeighborsClassifierAPI`, `RadiusNeighborsRegressorAPI`,
`NeighborDensity`, `NoveltyDetector`.

Constructor defaults follow sklearn: `n_neighbors=5` (20 for LOF),
`radius=1.0`, `algorithm="auto"`, `leaf_size=30` (40 for KDE and trees),
`metric="minkowski"`, `p=2`, `metric_params=None`, `n_jobs=None`;
KDE `bandwidth=1.0`, `kernel="gaussian"`, `metric="euclidean"`, `atol=rtol=0`,
`breadth_first=True`; NCA `n_components=None`, `init="auto"`,
`warm_start=False`, `max_iter=50`, `tol=1e-5`, `verbose=0`, `random_state=None`.

## Usage

```mojo
import numojo as nm
from moxie.neighbors import NearestNeighbors, KNeighborsClassifier, KernelDensity

var neighbors = NearestNeighbors(2)
neighbors.fit(x)
var result = neighbors.kneighbors(query.view())   # TopKResult
print(result.indices[0])

var classifier = KNeighborsClassifier(2, weights="distance")
classifier.fit(x, y)
var prediction = classifier.predict(query.view())

var kde = KernelDensity(bandwidth=0.5)
kde.fit(x)
print(kde.score(query))
```

```mojo
from moxie.neighbors import KDTree

var tree = KDTree(X, leaf_size=40, metric="euclidean")
var nearest = tree.query(Q, k=5)
var counts = tree.query_radius(Q, 0.5, count_only=True)
var density = tree.kernel_density(Q, h=0.2, return_log=True)
```

## Differences from scikit-learn

- Query results are typed records. `TopKResult` holds flat row-major
  `indices` and optional `(n_queries, k)` distances; `RadiusResult` adds
  ragged offsets. Tree `query_radius` returns `TreeRadiusResult` with either
  `neighbors` or `counts`.
- Distances in query records, and tree data/bounds, keep the feature dtype
  (Float32 stays Float32); sklearn returns Float64. KDE and tree densities are
  always Float64.
- Ties are broken by ascending training index on every backend; sklearn's tie
  selection is backend-dependent. Radius membership is inclusive.
- `kneighbors(X)` borrows the array (strided views allowed); `kneighbors()` /
  `None` excludes each training row's own index but keeps duplicates.
- `metric_params` is a typed `Metric[dtype]` record that replaces `metric`/`p`
  entirely, not a keyword dict. Custom distances are native structs
  implementing `DenseMetric`, passed as the `M` type parameter plus
  `metric_params=`; supported on brute, auto and BallTree (KDTree rejects them).
  Callback distances must be finite and nonnegative (infinity allowed).
- Custom weights are native `NeighborWeights` structs passed as the `W` type
  parameter with `weighting=`, or per call via `predict_with_weights`. Weights
  must be finite, nonnegative and shape-preserving.
- Classifier labels are a compile-time type parameter `Y` (`NDArray[dtype]`
  default, `NDArray[DType.int64]`, either float dtype, or `StringTarget`).
  `predict_proba` returns a list of Float64 arrays, one per output, even for
  single-output problems.
- LOF `contamination=None` means sklearn's `"auto"`; `set_params(contamination_auto=True)`
  restores it. LOF labels are floating ±1 arrays. `predict()` / `predict(None)`
  returns training labels from stored factors. Fit warnings are recorded in
  `fit_warnings`; radius prediction warnings go to stderr.
- KDE string bandwidths are `bandwidth_rule="scott"` / `"silverman"`.
  `set_params(bandwidth=...)` clears the rule. `tree_` is an optional
  `Variant[KDTree, BallTree]`. `sample_with_rng(n, rng)` advances a caller-owned
  `RandomState`; omitting `random_state` uses the shared process-default stream.
- NearestCentroid explicit priors use a Float64 array constructor overload;
  `get_params().priors` reads `"explicit"` in that case. Euclidean-only response
  methods raise an `AttributeError`-prefixed error under Manhattan; check
  `has_predict_proba()` first.
- NCA computes in Float64 regardless of input dtype. `callback` is a native
  `NCACallback` struct (second type parameter); an explicit initial matrix uses
  `init_matrix` / `set_params(init=matrix)`. `random_state=None` uses a fresh
  entropy-seeded stream; `fit(X, y, random_state=rng)` advances a caller stream.
- `get_params()` returns typed records; `set_params` takes a record or named
  keywords (omitted keywords leave fields unchanged; use the record to reset
  optionals to `None`). `fit`/`set_params` return a mutable borrow.
  `NearestNeighbors.fitted_samples()` and `fitted_algorithm()` expose fitted
  state. `KNeighborsClassifier` implements `moxie.multiclass.PairwiseInput`.
- KDE implements a typed `set_fit_request(sample_weight=...)`. Other Python
  metadata routing, `feature_names_in_`, reflection and pickling are absent.
- `n_jobs` is validated and stored but queries run serially.

## Known gaps and numerical limits

- No sparse input, sparse precomputed distances, graph methods, graph
  transformers or graph functions. No implicit densification.
- `fit` takes an NDArray only; sklearn's fit from a fitted neighbors object or
  tree is not supported.
- KDTree/BallTree require rank-two inputs and Minkowski `p >= 1`; `p < 1`,
  cosine, correlation and precomputed metrics are brute-force only. KDTree
  supports euclidean/l2/minkowski/p/manhattan/cityblock/l1/chebyshev/infinity;
  BallTree adds seuclidean, mahalanobis, hamming, canberra, braycurtis,
  jaccard, dice, rogerstanimoto, russellrao, sokalmichener, sokalsneath and
  haversine. `auto` picks KDTree, then BallTree, when features <= 15 and
  `k < n_samples / 2`, otherwise brute force.
- Degenerate Dice/Sokal-Sneath distances raise on BallTree instead of
  producing sklearn's NaNs.
- Omitted Mahalanobis `VI` / standardized-Euclidean `V` are inferred only for
  brute self queries (`X=None`); explicit queries need them supplied.
- KDE probability normalization is valid only for Euclidean distance. Only
  Gaussian and tophat kernels can sample (as in sklearn).
- Tree counters (`get_n_calls`, `get_tree_stats`) count actual work and need not
  equal sklearn's values.
- NCA: SVD sign/basis choices and the native L-BFGS trajectory can differ from
  LAPACK/SciPy on ill-conditioned problems; identical iteration counts and
  optima are not guaranteed. Training stores O(n²) sample pairs.
- Radius classification with `outlier_most_frequent=True` has not been
  compared across all backends and label types.
- Numerics follow [numerics](numerics.md); typical agreement with sklearn is
  ~2e-12 relative (Float64) and ~3e-6 (Float32) for queries.

## Internal structure

`src/moxie/neighbors/` holds the whole family in one package: metric kernels
in `_distance.mojo` and the brute-force top-k/radius engine and weighting in
`_query_engine.mojo`; spatial trees in `{_binary_tree,_kd_tree,_ball_tree,
_tree_engine}.mojo` with `VALID_METRICS` in `_metrics.mojo`; the estimators in
`{_unsupervised,_classification,_regression,_supervised,
_radius_classification,_radius_regression,_lof,_kde,_kde_sampling,
_nearest_centroid,_nca}.mojo`; and the shared contracts and traits in
`{_contracts,_base}.mojo`. `_api.mojo`, `_api_types.mojo` and
`_trees_api.mojo` hold unassembled deferred API declarations.

See [interfaces](interfaces.md) for the shared estimator contract.

## Notebooks

- [plot_classification.ipynb](../notebooks/neighbors/plot_classification.ipynb)
- [plot_kde_1d.ipynb](../notebooks/neighbors/plot_kde_1d.ipynb)
- [plot_lof_novelty_detection.ipynb](../notebooks/neighbors/plot_lof_novelty_detection.ipynb)
