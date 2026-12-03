# Clustering (`moxie.cluster`, mirrors `sklearn.cluster`)

All 27 public names of `sklearn.cluster` have native Mojo implementations for
dense input. Estimators are parametrized by a compile-time floating dtype
(`KMeans[DType.float32]`; the default is Float64) and accept rank-2 NuMojo
`NDArray[Float32]` or `NDArray[Float64]` matrices with samples in rows,
including positive or negative strided views. Labels, indices, orderings and
merge-tree links are `NDArray[DType.int64]`. Several algorithms compute in
Float64 regardless of input dtype, as sklearn does (OPTICS, agglomerative
trees, spectral methods, HDBSCAN probabilities and centers). Sparse input is
not supported anywhere in the family.

## Public API

| Name | Status | Key notes |
| --- | --- | --- |
| `KMeans` | implemented | Lloyd and Elkan, weighted fit/score, `predict`, `transform`, `fit_predict`, `fit_transform`, `get_feature_names_out`; `n_distinct_clusters_` extra attribute. |
| `k_means` | implemented | Returns `KMeansResult(centers, labels, inertia, n_iter)`; `n_iter` present only with `return_n_iter=True`. |
| `kmeans_plusplus` | implemented | Returns `KMeansPlusPlusResult(centers, indices)`; optional weights, squared norms, local trials. |
| `MiniBatchKMeans` | implemented | Weighted `fit` and `partial_fit`, predict/transform/score; `inertia_` and `n_iter_` are optionals. |
| `BisectingKMeans` | implemented | Both `bisecting_strategy` values, k-means++/random init, Lloyd/Elkan, tree-based `predict`. |
| `DBSCAN` | implemented | Signed sample weights, brute/KDTree/BallTree/auto radius queries, dense `precomputed`. No `predict`. |
| `dbscan` | implemented | Returns `DBSCANResult(core_sample_indices, labels)`. |
| `HDBSCAN` | implemented | Feature and precomputed input, EOM/leaf selection, optional centroids/medoids, `dbscan_clustering` cuts, many named metrics, typed callable distance. |
| `OPTICS` | implemented | Xi and DBSCAN extraction, cosine and Minkowski-family metrics, `precomputed`. |
| `compute_optics_graph` | implemented | Returns `OPTICSGraph(ordering, core_distances, reachability, predecessor)` in Float64. |
| `cluster_optics_dbscan` | implemented | Labels from Float64 reachability/core distances, Int64 ordering and `eps`. |
| `cluster_optics_xi` | implemented | Returns `OPTICSXiResult(labels, clusters)`; `xi=1` raises. |
| `AffinityPropagation` | implemented | Euclidean and precomputed affinity; `predict` after Euclidean fit only. |
| `affinity_propagation` | implemented | Requires a mutable `S`; returns `AffinityResult(cluster_centers_indices, labels, n_iter)`. |
| `MeanShift` | implemented | Explicit seeds, bin seeding, automatic bandwidth, `predict`. |
| `mean_shift` | implemented | Returns `MeanShiftResult(cluster_centers, labels)`. |
| `estimate_bandwidth` | implemented | Returns Float64; seeded, borrowed-stream or process-stream subsampling. |
| `get_bin_seeds` | implemented | Returns input dtype; empty result has shape `(0, d)`. |
| `AgglomerativeClustering` | partial | Ward/complete/average/single, unstructured only; `connectivity` and `memory` raise. |
| `FeatureAgglomeration` | partial | Same linkage scope; mean or typed custom pooling; Float64 output. |
| `linkage_tree` | partial | Unstructured single/average/complete; returns `MergeTree`; `n_clusters` ignored. |
| `ward_tree` | partial | Unstructured Ward; returns `MergeTree`; always builds the full tree. |
| `Birch` | partial | CF-tree fit, `partial_fit`, predict, transform; `n_clusters` is `Optional[Int]` only (no estimator value). |
| `SpectralClustering` | partial | Dense named/precomputed/callable affinities, all three `assign_labels`; no `nearest_neighbors` affinities, no `lobpcg`/`amg`. |
| `spectral_clustering` | partial | Dense affinity matrix input; same solver scope as the estimator. |
| `SpectralCoclustering` | implemented | Randomized and dense `arpack`-mode SVD; KMeans or MiniBatchKMeans assignment. |
| `SpectralBiclustering` | implemented | `bistochastic`, `scale`, `log`; `n_clusters` integer or pair via `BiclusterCount`. |

Native-only exports: the capability traits `Clusterer`, `PredictiveClusterer`,
`ClusterDistanceTransformer`, `IncrementalClusterer` and `Biclusterer`; the
`FeaturePooling` trait for custom FeatureAgglomeration pooling; `BiclusterCount`;
typed parameter records `SpectralClusteringParams`, `SpectralBiclusteringParams`
and `SpectralCoclusteringParams`; and the experimental archive schemas
`KMeansSchema` and `MiniBatchKMeansSchema` (see [serialization](serialization.md)).

## Usage

```mojo
import numojo as nm
from moxie.cluster import KMeans, kmeans_plusplus, DBSCAN

def main() raises:
    var x = nm.zeros[DType.float64](nm.Shape(4, 2))
    x[nm.Item(1, 0)] = 1
    x[nm.Item(2, 0)] = 10
    x[nm.Item(3, 0)] = 11

    var seeds = kmeans_plusplus(x, 2, random_state=42)
    print(seeds.indices)

    var model = KMeans(2, random_state=42, algorithm="elkan")
    _ = model.fit(x)
    print(model.labels_, model.inertia_)
    print(model.predict(x))
    print(model.transform(x))

    var db = DBSCAN(2.0, min_samples=2)
    var labels = db.fit_predict(x)
```

Persisting a fitted KMeans (the format is experimental):

```mojo
from moxie.cluster import KMeansSchema
from moxie.serialization import load_model, save_model

save_model[KMeansSchema[DType.float64]](model, "kmeans.moxie")
var restored = load_model[KMeansSchema[DType.float64]]("kmeans.moxie")
```

## Differences from scikit-learn

- `fit`, `partial_fit` and `set_params` mutate and return a borrow of the same
  estimator, so chains like `model.set_params(...).fit(X).predict(X)` work.
  Write `_ = model.fit(X)` to discard the borrow. See [interfaces](interfaces.md).
- `get_params()` returns a typed record (`KMeansParams`, `DBSCANParams`,
  `HDBSCANParams`, ...). `set_params` accepts that record or named keyword
  updates. Nullable parameters use nested optionals in keyword updates:
  `set_params(min_samples=Optional[Int]())` or
  `set_params(bandwidth=Optional[Float64](None))` resets to `None`; an
  omitted keyword leaves the value unchanged. `clone(model)` returns an
  unfitted estimator with copied configuration.
- The `copy` constructor keyword is stored as `copy_input` in parameter records
  because `Copyable` reserves `copy()`.
- Functions return named records (`KMeansResult`, `DBSCANResult`,
  `MeanShiftResult`, `AffinityResult`, `OPTICSGraph`, `OPTICSXiResult`,
  `MergeTree`) instead of tuples. Optional outputs are `Optional` fields.
- Learned attributes that sklearn creates conditionally are explicit optionals:
  `AgglomerativeClustering.distances_`, `Birch.labels_`, `Birch.root_`,
  `HDBSCAN.centroids_`/`medoids_`, `OPTICS.cluster_hierarchy_`,
  `AffinityPropagation.cluster_centers_` (absent after precomputed fit),
  `SpectralClustering.affinity_matrix_`. Read them with `.value()` after
  checking presence.
- Typed configuration replaces Python values: `KMeansInit[dtype]("k-means++")`
  or `KMeansInit[dtype](centers)` for `init`; `KMeansNInit` for `n_init`;
  `Preference()` / `Preference(value)` / `Preference(vector)` for
  AffinityPropagation (import from `moxie.cluster._affinity_propagation`);
  `OPTICSSize(3)` (count) or `OPTICSSize(Float64(0.1))` (fraction) from
  `moxie.cluster._optics`; `FullTree` for `compute_full_tree`;
  `HDBSCANCopy` for HDBSCAN's `copy` (boolean or `"warn"`); `BiclusterCount`
  for SpectralBiclustering's `n_clusters`.
- `metric_params` is a typed neighbors `Metric` record (import from
  `moxie.neighbors._distance`), e.g. `Metric[DType.float64]("minkowski", p=3, w=weights)`;
  its name must agree with `metric`. See [neighbors](neighbors.md).
- Callables are typed, non-capturing Mojo functions: HDBSCAN
  `metric="callable", metric_function=f` with
  `def(NDArray[DType.float64], Int, Int) thin raises -> Float64`; SpectralClustering
  `affinity="callable"` with either `affinity_kernel` (pairwise row callback) or
  `affinity_function` (whole-matrix callback). Custom FeatureAgglomeration
  pooling implements the `FeaturePooling` trait and is passed as a type
  parameter plus `native_pooling=` value; it sees one sample's feature group
  at a time and returns Float64.
- RNG: an integer `random_state` reseeds on every fit; `None` uses Moxie's
  shared process stream (`moxie.utils._random`, reseed with
  `seed_global_random_state`), not NumPy's. Overloads such as
  `fit(X, random_state=mutable_rng)` or `affinity_propagation(S, state)` borrow
  and advance a caller-owned `RandomState`.
- `p` in `dbscan` and `compute_optics_graph` is Float64; pass `p=2` where Python
  passes `p=None`.
- AffinityPropagation with precomputed input and `copy=False` uses
  `fit_inplace(mut X)`; plain `fit` rejects that combination. KMeans and
  BisectingKMeans with `copy_x=False` still allocate a centered working copy and
  never mutate the input.
- Python warnings are replaced by fields: `converged_` and
  `equal_similarities_` (AffinityPropagation), `n_distinct_clusters_` (KMeans),
  `n_clusters_warning_` (Birch), `fit_warnings` (HDBSCAN, SpectralClustering).
- Dense arrays carry no column names, so `feature_names_in_` is never recorded.
  `get_feature_names_out` returns a `List[String]` (`kmeans0`, `birch0`, ...)
  on KMeans, MiniBatchKMeans, BisectingKMeans, Birch and FeatureAgglomeration.
- Birch's CF tree uses integer node handles: `get_node(handle)` returns an owned
  `CFNode` snapshot; handles are invalid after refitting.
- Bicluster memberships are read through `biclusters_()` (owned copies of
  `rows_` / `columns_`), `get_indices(i)` and `get_submatrix(i, X)`.
- Metadata: `set_fit_request(sample_weight=...)` exists on DBSCAN, KMeans,
  MiniBatchKMeans and BisectingKMeans; the three centroid estimators also have
  `set_score_request`. These are consumed by typed parents such as
  [Pipeline](pipeline.md). There is no general Python metadata routing.
- Experimental persistence exists only for KMeans and MiniBatchKMeans.
  MiniBatchKMeans archives restore an owned partial-fit RNG stream.

## Known gaps and numerical limits

- No sparse input or sparse precomputed distances. Connectivity-constrained
  agglomerative clustering (including dense connectivity masks), structured
  `parents`, early-stopped trees and `nearest_neighbors` spectral affinities
  are not implemented and raise.
- Not available: callable KMeans/MiniBatchKMeans/BisectingKMeans `init`, scalar
  sample weights for the k-means family, estimator-valued Birch `n_clusters`,
  joblib `memory` caching (AgglomerativeClustering, OPTICS), Python callables
  as metrics, `set_output`/dataframe output.
- DBSCAN and OPTICS support Euclidean, Manhattan, Chebyshev, Minkowski
  (optionally weighted) and their aliases; OPTICS also cosine. Other metrics
  raise. Agglomerative metrics: Euclidean, Manhattan, cosine, Chebyshev,
  precomputed (Ward requires Euclidean). HDBSCAN supports a much wider named
  set, with per-backend restrictions mirroring sklearn (trees reject weighted
  metrics).
- HDBSCAN raises `ValueError` when a core distance is undefined (e.g. too few
  defined pair distances with nan-Euclidean, correlation or weighted metrics),
  where sklearn can return a hierarchy containing NaN.
- `n_jobs` is stored but neighbor queries, HDBSCAN linkage and MeanShift run
  serially.
- Spectral methods: the default and `"arpack"` eigen solvers use a dense
  Jacobi factorization with sklearn's eigenpair selection; `eigen_tol` is
  validated but the solver uses its own convergence threshold. Bicluster
  `"arpack"` uses a dense Golub-Kahan SVD, and `n_svd_vecs` is only validated.
  Repeated eigenvalues or singular values can change partitions or basis
  choice. These are dense O(n^2) memory paths.
- KMeans-family Float32 limits: norm/dot prediction can lose distinctions with
  large common coordinate offsets, and nearly tied k-means++ potentials can pick
  different candidates than BLAS-backed sklearn. Center/rescale or use Float64.
- Near ties can change discrete results: AffinityPropagation exemplars on
  Euclidean input, OPTICS ordering under cosine, Birch split orientation
  (sibling order and label numbering), BisectingKMeans sibling orientation,
  MeanShift nearest-center ties.
- MeanShift and `get_bin_seeds` scale explicit bandwidth grids in Float32
  (Python-float semantics); automatic bandwidth scales in Float64.
- MiniBatchKMeans operations are not transactional on failure; with
  `compute_labels=False`, a one-step fit raises because the smoothed inertia is
  undefined.
- `cluster_optics_xi` rejects `xi=1` (sklearn divides by zero there).

## Internal structure

- `src/moxie/cluster/` holds the whole family in one package: capability
  traits (`_base`) and shared records (`_contracts`: `MergeTree`, label
  validation); one or more modules per algorithm (k-means, mini-batch,
  bisecting, affinity propagation, DBSCAN, HDBSCAN, OPTICS, mean shift,
  agglomerative, Birch, spectral clustering and spectral biclustering); and the
  private Lloyd/Elkan/mini-batch kernels shared by the k-means family and Birch
  in `_centroid_engine.mojo` and `_centroid_selection.mojo`.
- The x86-simd-sort licence is `LICENSES/cluster-x86-simd-sort.txt`; per-algorithm
  provenance notices are `LICENSES/cluster-<algorithm>-NOTICES`.
- Radius and kNN queries come from `moxie.neighbors`; the spectral Laplacian and
  eigensolver from [manifold](manifold.md); SVD/QR from [linalg](linalg.md).

## Notebooks

- [plot_agglomerative_dendrogram.ipynb](../notebooks/cluster/plot_agglomerative_dendrogram.ipynb)
- [plot_bicluster_newsgroups.ipynb](../notebooks/cluster/plot_bicluster_newsgroups.ipynb)
- [plot_cluster_comparison.ipynb](../notebooks/cluster/plot_cluster_comparison.ipynb)
- [plot_coin_segmentation.ipynb](../notebooks/cluster/plot_coin_segmentation.ipynb)
- [plot_dbscan.ipynb](../notebooks/cluster/plot_dbscan.ipynb)
- [plot_hdbscan.ipynb](../notebooks/cluster/plot_hdbscan.ipynb)
- [plot_kmeans_digits.ipynb](../notebooks/cluster/plot_kmeans_digits.ipynb)
- [plot_mean_shift.ipynb](../notebooks/cluster/plot_mean_shift.ipynb)
- [plot_optics.ipynb](../notebooks/cluster/plot_optics.ipynb)
- [plot_segmentation_toy.ipynb](../notebooks/cluster/plot_segmentation_toy.ipynb)
- [plot_spectral_biclustering.ipynb](../notebooks/cluster/plot_spectral_biclustering.ipynb)
- [plot_spectral_coclustering.ipynb](../notebooks/cluster/plot_spectral_coclustering.ipynb)
