# Cluster API coverage and tracker #26 disposition

Reviewed Moxie at 7e329b3b against the clean local scikit-learn 1.10.dev0
checkout at 4358542a1bd39af2e7e1cbace8b9fed067473c5b. The reference inventory
is [sklearn.cluster.__all__][sklearn]. The native package is assembled from
the [root manifest](../DEPENDENCIES.json) and [cluster exports](../families/cluster/EXPORTS.json).
All 27 reference names have native implementations. The family uses dense
Float32 and Float64 NuMojo arrays within the contracts below. The October count of 22 and its missing-algorithm
probe describe an earlier revision.

## Public API

Code and test links point to current sources. The validation section records
which tests ran in this review.

| Pinned public name | Native surface | Source and test evidence | Remaining coverage and follow-up |
| --- | --- | --- | --- |
| `DBSCAN` | Weighted fit and fit_predict, core indices, components, labels, feature count and fit-weight requests. Supports dense precomputed input. | [source](../families/cluster/algorithms/dbscan/src/moxie/cluster/_dbscan.mojo), [API](../families/cluster/algorithms/dbscan/docs/api.md), [test_dbscan.mojo](../families/cluster/algorithms/dbscan/tests/test_dbscan.mojo), [parity.py](../families/cluster/algorithms/dbscan/tests/parity.py) | Query metric subset, typed metric parameters and serial scheduling follow neighbors. Extend callable and remaining metric coverage with that owner. |
| `HDBSCAN` | Fit, fit_predict, probabilities, special nonfinite labels, optional centers, and strict DBSCAN* cuts. Covers dense precomputed input and named, parameterized and callable distances. | [source](../families/cluster/algorithms/hdbscan/src/moxie/cluster/_hdbscan.mojo), [API](../families/cluster/algorithms/hdbscan/docs/api.md), [estimator_driver.mojo](../families/cluster/algorithms/hdbscan/tests/estimator_driver.mojo), [estimator_parity.py](../families/cluster/algorithms/hdbscan/tests/estimator_parity.py) | Metric/backend limits are in the API and linkage guides. Undefined cores raise because cuts need a valid hierarchy. Jobs select pairwise evaluation semantics in serial execution. Brute weighted Minkowski preserves SciPy overflow semantics for zero-weight coordinates. Tree semantics follow the shared metric. |
| `OPTICS` | Fit, fit_predict, ordering, core distances, reachability, predecessor, labels and optional Xi hierarchy. Metrics include cosine. | [source](../families/cluster/algorithms/optics/src/moxie/cluster/_optics.mojo), [API](../families/cluster/algorithms/optics/docs/api.md), [test_optics.mojo](../families/cluster/algorithms/optics/tests/test_optics.mojo), [parity.py](../families/cluster/algorithms/optics/tests/parity.py), [cosine_parity.py](../families/cluster/algorithms/optics/tests/cosine_parity.py) | Extend the metric subset with neighbors. Joblib caching and arbitrary callbacks lack native equivalents. Near-tied cosine reachability can reorder samples. |
| `AffinityPropagation` | Euclidean and precomputed fit, fit_predict, centers, exemplar indices, labels, iteration count and Euclidean prediction. Convergence and equal-similarity flags expose diagnostics. | [source](../families/cluster/algorithms/affinity/src/moxie/cluster/_affinity_propagation.mojo), [API](../families/cluster/algorithms/affinity/docs/api.md), [test_affinity.mojo](../families/cluster/algorithms/affinity/tests/test_affinity.mojo), [parity.py](../families/cluster/algorithms/affinity/tests/parity.py) | None uses the native process stream. In-place precomputed copy=False uses fit_inplace with a mutable array. Documented numerical ties can select different exemplars. |
| `AgglomerativeClustering` | Unstructured Ward, single, complete and average. Fit, fit_predict, tree, labels, counts and optional distances. | [source](../families/cluster/algorithms/agglomerative/src/moxie/cluster/_agglomerative.mojo), [API](../families/cluster/algorithms/agglomerative/docs/api.md), [test_agglomerative.mojo](../families/cluster/algorithms/agglomerative/tests/test_agglomerative.mojo), [parity.py](../families/cluster/algorithms/agglomerative/tests/parity.py) | Structured linkage, graph completion and early stopping await deferred connectivity work. Joblib caching and Python metric callables are unavailable. The supported dense distance subset is in the API guide. |
| `Birch` | CF-tree fit, fit_predict, partial_fit including finalization without data, predict, transform and feature names. Optional labels and node handles represent CF state. | [source](../families/cluster/algorithms/birch/src/moxie/cluster/_birch.mojo), [API](../families/cluster/algorithms/birch/docs/api.md), [test_birch.mojo](../families/cluster/algorithms/birch/tests/test_birch.mojo), [parity.py](../families/cluster/algorithms/birch/tests/parity.py) | Estimator-valued n_clusters lacks a typed arbitrary estimator seam. Add a final-clustering capability and parity for custom estimators. Near-tied global reductions can renumber clusters. |
| `BisectingKMeans` | Both bisection strategies, weighted fit and scoring, tree predict, transform, fit_predict, feature names, labels, centers and inertia. | [source](../families/cluster/algorithms/bisecting/src/moxie/cluster/_bisect_k_means.mojo), [API](../families/cluster/algorithms/bisecting/docs/api.md), [test_bisecting.mojo](../families/cluster/algorithms/bisecting/tests/test_bisecting.mojo), [parity.py](../families/cluster/algorithms/bisecting/tests/parity.py) | The shared centroid engine has the KMeans near-tie limitations. Typed initialization excludes Python callbacks. Extend callback and near-tie coverage at the centroid owner. |
| `FeatureAgglomeration` | Fit, fit_transform, transform, inverse_transform, names, tree attributes and mean or typed custom pooling. | [source](../families/cluster/algorithms/agglomerative/src/moxie/cluster/_agglomerative.mojo), [API](../families/cluster/algorithms/agglomerative/docs/api.md), [test_agglomerative.mojo](../families/cluster/algorithms/agglomerative/tests/test_agglomerative.mojo), [parity.py](../families/cluster/algorithms/agglomerative/tests/parity.py) | Same linkage, metric and caching scope as AgglomerativeClustering. Native pooling sees one group of features per sample and returns Float64. Python axis-aware pooling and set_output need different container and callback contracts. |
| `KMeans` | Lloyd and Elkan, weighted fit and score, fit_predict, fit_transform, predict, transform, names, centers, labels, inertia and iteration count. | [source](../families/cluster/algorithms/kmeans/src/moxie/cluster/_kmeans.mojo), [API](../families/cluster/algorithms/kmeans/docs/api.md), [test_kmeans.mojo](../families/cluster/algorithms/kmeans/tests/test_kmeans.mojo), [parity.py](../families/cluster/algorithms/kmeans/tests/parity.py), [search_parity.py](../families/cluster/algorithms/kmeans/tests/search_parity.py) | Callable initialization needs a typed initializer. Current init accepts arrays or supported strings. copy_x=False still uses owned working storage. Existing parity reports large offsets and near ties where Float32 reductions can change labels. |
| `MeanShift` | Fit, fit_predict and predict. Explicit seeds, bin seeds, automatic bandwidth, centers, labels and iteration count. | [source](../families/cluster/algorithms/mean_shift/src/moxie/cluster/_mean_shift.mojo), [API](../families/cluster/algorithms/mean_shift/docs/api.md), [test_mean_shift.mojo](../families/cluster/algorithms/mean_shift/tests/test_mean_shift.mojo), [parity.py](../families/cluster/algorithms/mean_shift/tests/parity.py) | Queries and seed updates are serial. Explicit bandwidth retains Float32 grid scaling. NumPy scalar type promotion cannot be inferred from a single Mojo Float64 argument. Automatic bandwidth uses Float64 scaling. |
| `MiniBatchKMeans` | Weighted fit and partial_fit, fit_predict, fit_transform, predict, transform, score, names, centers, labels, optional inertia/iterations and step count. | [source](../families/cluster/algorithms/minibatch/src/moxie/cluster/_mini_batch_kmeans.mojo), [API](../families/cluster/algorithms/minibatch/docs/api.md), [test_minibatch.mojo](../families/cluster/algorithms/minibatch/tests/test_minibatch.mojo), [parity.py](../families/cluster/algorithms/minibatch/tests/parity.py) | Same callable and numerical limits as KMeans. Failed operations are not transactional. Direct weighted partial_fit works. Routing its weights needs a native consumer contract. |
| `SpectralBiclustering` | Bistochastic, scale and log fit. Accepts integer or rectangular counts and exposes row/column partitions, membership arrays and all bicluster queries. | [source](../families/cluster/algorithms/bicluster/src/moxie/cluster/_spectral_biclustering.mojo), [API](../families/cluster/algorithms/bicluster/docs/api.md), [driver.mojo](../families/cluster/algorithms/bicluster/tests/driver.mojo), [parity.py](../families/cluster/algorithms/bicluster/tests/parity.py) | Native dense SVD substitutes for iterative ARPACK. n_svd_vecs is validated for that path without tuning workspace. Tied subspaces can differ. Zero or overflowing normalization is rejected. Compare repeated singular modes by membership. |
| `SpectralClustering` | Named, precomputed and native callable affinities. All three assignment methods. Fit, fit_predict, labels, affinity snapshot and diagnostics. | [source](../families/cluster/algorithms/spectral/src/moxie/cluster/_spectral.mojo), [API](../families/cluster/algorithms/spectral/docs/api.md), [driver.mojo](../families/cluster/algorithms/spectral/tests/driver.mojo), [parity.py](../families/cluster/algorithms/spectral/tests/parity.py) | Default and arpack use dense Jacobi with reference eigenpair selection. eigen_tol is validated but the dense solver uses its own convergence threshold. LOBPCG and AMG need native solver support. Nearest-neighbor graph affinities are deferred with sparsity. Repeated eigenvalues can change the partition. |
| `SpectralCoclustering` | Randomized and dense arpack-compatible SVD, KMeans/MiniBatchKMeans assignment, row/column labels, membership masks and bicluster queries. | [source](../families/cluster/algorithms/bicluster/src/moxie/cluster/_spectral_coclustering.mojo), [API](../families/cluster/algorithms/bicluster/docs/api.md), [driver.mojo](../families/cluster/algorithms/bicluster/tests/driver.mojo), [parity.py](../families/cluster/algorithms/bicluster/tests/parity.py) | Same dense SVD and tied subspace limitations as SpectralBiclustering. Requires a retained component and finite positive normalization after shifting. Sparse text matrices belong to the sparsity backlog. |
| `affinity_propagation` | Dense similarity input returns exemplar indices, labels and optional iteration count in a record. | [source](../families/cluster/algorithms/affinity/src/moxie/cluster/_affinity_propagation.mojo), [API](../families/cluster/algorithms/affinity/docs/api.md), [test_affinity.mojo](../families/cluster/algorithms/affinity/tests/test_affinity.mojo), [parity.py](../families/cluster/algorithms/affinity/tests/parity.py) | Mutable in-place overload and explicit RNG for None follow the estimator's ownership and RNG contracts. Near-degenerate similarities inherit the estimator's numerical limits. |
| `cluster_optics_dbscan` | Extracts labels from reachability, core distance, ordering and eps. | [source](../families/cluster/algorithms/optics/src/moxie/cluster/_optics.mojo), [API](../families/cluster/algorithms/optics/docs/api.md), [test_optics.mojo](../families/cluster/algorithms/optics/tests/test_optics.mojo), [parity.py](../families/cluster/algorithms/optics/tests/parity.py) | Native validation requires correctly shaped arrays and a valid permutation. |
| `cluster_optics_xi` | Returns labels and nested cluster ranges with typed integer/fraction sizes and predecessor correction. | [source](../families/cluster/algorithms/optics/src/moxie/cluster/_optics.mojo), [API](../families/cluster/algorithms/optics/docs/api.md), [test_optics.mojo](../families/cluster/algorithms/optics/tests/test_optics.mojo), [parity.py](../families/cluster/algorithms/optics/tests/parity.py) | xi=1 raises explicitly on a degenerate boundary that is admitted by the reference validator. Pin reference behavior there before supporting it. |
| `compute_optics_graph` | Builds Float64 graph vectors in a typed record. Named metrics include cosine. | [source](../families/cluster/algorithms/optics/src/moxie/cluster/_optics.mojo), [API](../families/cluster/algorithms/optics/docs/api.md), [test_optics.mojo](../families/cluster/algorithms/optics/tests/test_optics.mojo), [parity.py](../families/cluster/algorithms/optics/tests/parity.py), [cosine_parity.py](../families/cluster/algorithms/optics/tests/cosine_parity.py) | Shares OPTICS query limitations. p is Float64, so callers supply 2 explicitly for Python p=None. |
| `dbscan` | Dense functional weighted clustering with owned core indices and labels. | [source](../families/cluster/algorithms/dbscan/src/moxie/cluster/_dbscan.mojo), [API](../families/cluster/algorithms/dbscan/docs/api.md), [test_dbscan.mojo](../families/cluster/algorithms/dbscan/tests/test_dbscan.mojo), [parity.py](../families/cluster/algorithms/dbscan/tests/parity.py) | Shares DBSCAN's typed metric subset. p is Float64. Use 2 for the Python None default. |
| `estimate_bandwidth` | Quantile estimate, sampled rows with seed or borrowed stream, Float64 return. | [source](../families/cluster/algorithms/mean_shift/src/moxie/cluster/_mean_shift.mojo), [API](../families/cluster/algorithms/mean_shift/docs/api.md), [test_mean_shift.mojo](../families/cluster/algorithms/mean_shift/tests/test_mean_shift.mojo), [parity.py](../families/cluster/algorithms/mean_shift/tests/parity.py) | Serial neighbor backend. Extreme distances inherit neighbor overflow/underflow limits. |
| `get_bin_seeds` | Half-even grid and minimum frequency, typed rank-two result, owns returned input copy for zero or ineffective binning. | [source](../families/cluster/algorithms/mean_shift/src/moxie/cluster/_mean_shift.mojo), [API](../families/cluster/algorithms/mean_shift/docs/api.md), [test_mean_shift.mojo](../families/cluster/algorithms/mean_shift/tests/test_mean_shift.mojo), [parity.py](../families/cluster/algorithms/mean_shift/tests/parity.py) | The public helper always scales in Float32 and returns input dtype. NumPy Float64 scalar semantics would need an explicit mode. Empty output uses shape (0,d). |
| `k_means` | Weighted functional fit, typed init and restarts, centers, labels, inertia and optional iteration count. | [source](../families/cluster/algorithms/kmeans/src/moxie/cluster/_kmeans.mojo), [API](../families/cluster/algorithms/kmeans/docs/api.md), [test_kmeans.mojo](../families/cluster/algorithms/kmeans/tests/test_kmeans.mojo), [parity.py](../families/cluster/algorithms/kmeans/tests/parity.py) | Callable init and scalar weights require a new typed overload. Working storage and numerical differences follow KMeans. |
| `kmeans_plusplus` | Weighted centers and Int64 indices, optional norms/local trials and borrowed stream. | [source](../families/cluster/algorithms/kmeans/src/moxie/cluster/_kmeans.mojo), [API](../families/cluster/algorithms/kmeans/docs/api.md), [test_kmeans.mojo](../families/cluster/algorithms/kmeans/tests/test_kmeans.mojo), [parity.py](../families/cluster/algorithms/kmeans/tests/parity.py) | Float32 supplied norms are validated but recomputed at widened precision. Near ties can select different indices. Retain the RNG/near-tie regression when extending coverage. |
| `linkage_tree` | Unstructured single, average and complete merge tree with optional distances and absent parents. n_clusters is ignored on this path. | [source](../families/cluster/algorithms/agglomerative/src/moxie/cluster/_agglomerative.mojo), [API](../families/cluster/algorithms/agglomerative/docs/api.md), [test_agglomerative.mojo](../families/cluster/algorithms/agglomerative/tests/test_agglomerative.mojo), [parity.py](../families/cluster/algorithms/agglomerative/tests/parity.py) | Connectivity, parents for structured graphs and early stopping await deferred structured linkage. Native metric options follow the agglomerative API. |
| `mean_shift` | Functional MeanShift exposes seeds, binning, bandwidth and clustering options. Returns centers and labels in an owned result. | [source](../families/cluster/algorithms/mean_shift/src/moxie/cluster/_mean_shift.mojo), [API](../families/cluster/algorithms/mean_shift/docs/api.md), [test_mean_shift.mojo](../families/cluster/algorithms/mean_shift/tests/test_mean_shift.mojo), [parity.py](../families/cluster/algorithms/mean_shift/tests/parity.py) | Shares serial backend and seed precision rules with MeanShift. |
| `spectral_clustering` | Dense precomputed spectral clustering with all three assignments, typed eigen options and seed or explicit stream. | [source](../families/cluster/algorithms/spectral/src/moxie/cluster/_spectral.mojo), [API](../families/cluster/algorithms/spectral/docs/api.md), [driver.mojo](../families/cluster/algorithms/spectral/tests/driver.mojo), [parity.py](../families/cluster/algorithms/spectral/tests/parity.py) | Shares dense solver/tolerance and tied-eigenspace limits with SpectralClustering. Sparse affinity, LOBPCG and AMG lack supported implementations. |
| `ward_tree` | Unstructured Ward merge tree and optional distances. Validates positive n_clusters when supplied. Builds a full tree. | [source](../families/cluster/algorithms/agglomerative/src/moxie/cluster/_agglomerative.mojo), [API](../families/cluster/algorithms/agglomerative/docs/api.md), [test_agglomerative.mojo](../families/cluster/algorithms/agglomerative/tests/test_agglomerative.mojo), [parity.py](../families/cluster/algorithms/agglomerative/tests/parity.py) | Structured connectivity, returned parents and partial trees await the deferred sparse graph work. |

## Native extensions

| Export | Contract | Source and test |
| --- | --- | --- |
| `Clusterer` | Typed cluster identity and fit_predict. | [source](../families/cluster/src/moxie/cluster/_base.mojo), [test](../families/cluster/tests/test_contracts.mojo) |
| `PredictiveClusterer` | Adds prediction on unseen rows. | [source](../families/cluster/src/moxie/cluster/_base.mojo), [test](../families/cluster/tests/test_contracts.mojo) |
| `ClusterDistanceTransformer` | Adds a transform result type for centroid distances. | [source](../families/cluster/src/moxie/cluster/_base.mojo), [test](../families/cluster/tests/test_contracts.mojo) |
| `IncrementalClusterer` | Adds partial_fit. Weighted overloads are estimator-specific. | [source](../families/cluster/src/moxie/cluster/_base.mojo), [test](../families/cluster/algorithms/minibatch/tests/test_minibatch.mojo) |
| `Biclusterer` | Typed membership queries and submatrix extraction. | [source](../families/cluster/src/moxie/cluster/_base.mojo), [test](../families/cluster/algorithms/bicluster/tests/driver.mojo) |
| `FeaturePooling` | Compile-time reducer for one feature group from one sample. | [source](../families/cluster/algorithms/agglomerative/src/moxie/cluster/_agglomerative.mojo), [test](../families/cluster/algorithms/agglomerative/tests/test_agglomerative.mojo) |
| `BiclusterCount` | Integer or pair of row and column cluster counts. | [source](../families/cluster/algorithms/bicluster/src/moxie/cluster/_spectral_biclustering.mojo), [test](../families/cluster/algorithms/bicluster/tests/driver.mojo) |
| `SpectralBiclusteringParams` | Typed checkerboard configuration for parameter access and cloning. | [source](../families/cluster/algorithms/bicluster/src/moxie/cluster/_spectral_biclustering.mojo), [test](../families/cluster/algorithms/bicluster/tests/driver.mojo) |
| `SpectralCoclusteringParams` | Typed co-clustering configuration for parameter access and cloning. | [source](../families/cluster/algorithms/bicluster/src/moxie/cluster/_spectral_coclustering.mojo), [test](../families/cluster/algorithms/bicluster/tests/driver.mojo) |
| `SpectralClusteringParams` | Typed spectral configuration with affinity and solver options. | [source](../families/cluster/algorithms/spectral/src/moxie/cluster/_spectral.mojo), [test](../families/cluster/algorithms/spectral/tests/driver.mojo) |
| `KMeansSchema` | Experimental archive for configuration and fitted state. | [source](../families/cluster/algorithms/kmeans/src/moxie/cluster/_kmeans_serialization.mojo), [test](../families/cluster/tests/test_kmeans_serialization.mojo) |
| `MiniBatchKMeansSchema` | Experimental archive with incremental state and owned RNG. | [source](../families/cluster/algorithms/minibatch/src/moxie/cluster/_mini_batch_serialization.mojo), [test](../families/cluster/tests/test_minibatch_serialization.mojo) |

## Native conventions

- Compile-time dtype and capability traits determine accepted input and methods.
  Cluster labels, indices and tree links use Int64. Functions return owned
  named records. Optional learned fields represent absent state explicitly.
  Bicluster membership uses a method returning owned masks. Birch CF nodes use
  model-local integer handles.
- Fit, partial_fit and set_params return mutable borrows. Parameter records
  and typed keyword updates replace dynamic dictionaries. Cloning copies
  configuration into an unfitted estimator. Unsupported operations are omitted
  or raise descriptive Mojo errors. Python warning filters are unavailable.
  Some estimators record warnings and the centroid family documents its fallbacks.
- Dense arrays lack input column metadata, so feature_names_in_ is absent.
  KMeans, MiniBatchKMeans, BisectingKMeans, Birch and FeatureAgglomeration
  expose native get_feature_names_out. Dataframe output and set_output require
  a compatible family container API. See [feature-name contracts](../families/cluster/tests/test_cluster_feature_names.mojo)
  and [pinned comparisons](../families/cluster/tests/feature_names_parity.py).
- Native fit-weight requests exist for DBSCAN, KMeans, MiniBatchKMeans and
  BisectingKMeans. The three centroid estimators also expose score-weight
  requests. Both require a typed caller such as Pipeline. Python's general
  metadata routing and container semantics remain out of scope. See the
  [shared contract](../docs/interfaces.md#sample-weight-requests) and
  [pipeline weight contracts](../tests/pipeline/test_pipeline_cluster_score.mojo).
- Experimental persistence is opt-in. The current schemas cover
  [KMeans](../families/cluster/algorithms/kmeans/src/moxie/cluster/_kmeans_serialization.mojo)
  and [MiniBatchKMeans](../families/cluster/algorithms/minibatch/src/moxie/cluster/_mini_batch_serialization.mojo).
  Other estimators still require family-owned schemas, validation and
  fitted/unfitted round-trip tests. MiniBatchKMeans archives preserve owned
  update state and leave external random streams to the caller.

## Original tracker parts

| Part | Disposition | Current evidence and remaining action |
| --- | --- | --- |
| 1. Cluster terminal in Pipeline | Delivered for dense typed pipelines | [Pipeline factory](../src/moxie/_pipeline_api.mojo), [cluster contracts](../tests/pipeline/test_pipeline_cluster.mojo), [score parity](../tests/pipeline/cluster_score_parity.py), [digits](../notebooks/cluster/plot_kmeans_digits.ipynb) and [DBSCAN](../notebooks/cluster/plot_dbscan.ipynb). Cluster fit_predict, optional terminal methods, cloning and typed parameter edits have evidence. Fitted terminal access uses the typed estimator field. |
| 2. SpectralClustering and spectral_clustering | Delivered for dense scope | [Spectral driver](../families/cluster/algorithms/spectral/tests/parity.py), [manifold solver](../families/manifold/docs/spectral.md), [toy](../notebooks/cluster/plot_segmentation_toy.ipynb) and [coin](../notebooks/cluster/plot_coin_segmentation.ipynb). The [cluster comparison](../notebooks/cluster/plot_cluster_comparison.ipynb) also exercises spectral and HDBSCAN partitions. Preserve solver/graph limits above. Coin discretization can differ even with a comparable embedding because SVD can choose a different null-space basis. |
| 3. HDBSCAN | Delivered for dense scope | [Public estimator](../families/cluster/algorithms/hdbscan/src/moxie/cluster/_hdbscan.mojo), [linkage](../families/cluster/algorithms/hdbscan/src/moxie/cluster/_hdbscan_linkage.mojo), [estimator parity](../families/cluster/algorithms/hdbscan/tests/estimator_parity.py) and [gallery](../notebooks/cluster/plot_hdbscan.ipynb). Historical deliveries through 95e93c8f are integrated. The interrupted weighted Minkowski fix is integrated as f2ea3c1e. See the HDBSCAN row for metric limits and defined-core handling. |
| 4. Constrained agglomerative clustering | Deferred by maintainer | Dense connectivity arguments are explicitly rejected. The structured reference uses sparse graph conversion and completion. Track implementation, full/partial tree and disconnected graph cases in the local sparsity backlog at ../moxie-sparsity/sources/pr-26.md. |
| 5. Cluster model selection | Delivered for the KMeans acceptance case | [Native KMeans search/CV parity](../families/cluster/algorithms/kmeans/tests/search_parity.py) and [digits notebook](../notebooks/cluster/plot_kmeans_digits.ipynb) use typed parameter appliers, default negative inertia and explicit silhouette scoring. Other clusterers need their own scorer/parameter fixtures. |
| 6. Build | Historical Snappy repair integrated and precompile verified | The resolved codec in the root manifest is a locked Mojo artifact. The current scoped assembler confirmed live owner paths, source bytes, assets and exports. The baseline package precompiled with the locked codec. Direct use of the locked environment requires its Mojo paths and the codec at the manifest location. Whole-root acceptance remains with #20 part 1. |
| 7. Spectral bi/co-clustering | Delivered for dense scope | [Bicluster parity](../families/cluster/algorithms/bicluster/tests/parity.py), [checkerboards](../notebooks/cluster/plot_spectral_biclustering.ipynb), [co-clustering](../notebooks/cluster/plot_spectral_coclustering.ipynb) and [bounded newsgroups fixture](../notebooks/cluster/plot_bicluster_newsgroups.ipynb). The newsgroups result exercises a corpus subset because the native example uses dense storage. Sparse end-to-end coverage awaits the sparsity owner. |
| 8. Pipeline rebind diagnostic | Delivered for reported composition | [KMeans to GaussianNB contract](../tests/pipeline/test_kmeans_gaussian_nb.mojo), [pinned parity](../tests/pipeline/kmeans_gaussian_nb_parity.py), and [mixed-dtype rejection](../tests/pipeline/negative/cluster_pipeline_type_mismatch.mojo). Same-dtype native arrays compose directly. Mixed dtypes require a conversion step. |
| 9. MeanShift seed promotion | Delivered for automatic bandwidth | [MeanShift source](../families/cluster/algorithms/mean_shift/src/moxie/cluster/_mean_shift.mojo) and [pinned parity](../families/cluster/algorithms/mean_shift/tests/parity.py). Automatic fitting uses widened grid scaling. Explicit values use the documented Python-float convention, including values supplied by the caller from estimate_bandwidth. |
| 10. Cosine, pooling and schemas | Delivered for named slices | [Cosine parity](../families/cluster/algorithms/optics/tests/cosine_parity.py), [native pooling contracts](../families/cluster/algorithms/agglomerative/tests/test_agglomerative.mojo), [KMeans archive](../families/cluster/tests/test_kmeans_serialization.mojo) and [MiniBatchKMeans archive](../families/cluster/tests/test_minibatch_serialization.mojo). Other OPTICS metrics still depend on query support. Additional archives need independent schemas. |
| 11. Native adaptations | Informational | The native conventions above supersede the original blanket claim about metadata routing. Sparse input remains deferred, including sparse precomputed input. |

## Current validation

Compiled against the current live assembly using the existing Mojo 1.0.0 /
MAX 26.5.0 environment. The build used contraction disabled and private
outputs under `families/cluster/builds/`. Assembly used a private copy
of the locked Snappy artifact at the manifest's ignored path. Assembly
ownership, asset and export verification passed.
The family runner precompiled the baseline package. The fresh compile and
runtime scope then narrowed to the binaries listed below.

| Fresh check | Result |
| --- | --- |
| AffinityPropagation native contracts and example | Float32 and Float64 contracts passed. The example returned the expected two clusters. The new contracts cover default fit_predict, independent labels, failed fit, the mutable helper and consecutive calls on the shared stream. |
| AffinityPropagation [pinned parity](../families/cluster/algorithms/affinity/tests/parity.py) | 304 comparisons passed. Six added cases cover the default stream for Euclidean and precomputed fitting, including exact next-word comparison and the no-draw equal-similarity path. |
| HDBSCAN estimator [contracts and parity](../families/cluster/algorithms/hdbscan/tests/estimator_parity.py) | Float32 and Float64 contracts passed. 1,172 estimator comparisons, 11,720 cuts, 218 rejection cases, 44 native undefined-weight rejections and 76 native undefined-core rejections passed. |
| HDBSCAN kernel parity | [Feature linkage](../families/cluster/algorithms/hdbscan/tests/feature_parity.py) passed 1,710 comparisons and 28 rejections. [Hierarchy](../families/cluster/algorithms/hdbscan/tests/hierarchy_parity.py) passed 210 comparisons and 22 rejections. [Tree extraction](../families/cluster/algorithms/hdbscan/tests/tree_parity.py) passed 3,549 comparisons, 144 precomputed compositions, three matching reference errors and 10 rejections. |
| Cluster capability, lifecycle, feature-name and archive contracts | Family capability, plumbing contracts for storage and labels, fluent fitting, feature names, KMeans archives and MiniBatchKMeans incremental continuation passed. The pinned feature-name driver matched 62 expected name lists. |
| KMeans search and CV | Both dtypes matched the pinned reference for 15 grid fold scores, eight standalone CV scores, ranks, selection and the refit. |
| KMeans to GaussianNB | Native contracts passed. Pinned labels and predictions matched in both dtypes on fit and refit, with probability errors within the driver's dtype tolerances. The mixed-dtype compile-fail probe reported the intended diagnostic. |

The focused builds used the [family runner's](../families/cluster/tools/check.py)
live assembly and compiler options. The KMeans compositions used the
existing pinned sklearn binary package for Python validation, with each
driver verifying the oracle Python sources against the clean checkout.
The HDBSCAN drivers compile pinned Cython kernels locally and execute the
pinned estimator source. The AffinityPropagation driver extracts the pinned
estimator, distance and RNG bodies with dense validation plumbing.

The October audit, November delivery reports and gallery notebooks remain
historical evidence for the other configurations. This closure reran the
checks above for the changed behavior and the named composition and family
contracts. It leaves the remaining algorithm sweeps, gallery execution and
root-wide acceptance to their existing owners.

## Interrupted work and implementation PRs

The interrupted moxie-ticket-26 checkout was inspected read-only. Its committed
cluster history through the Mahalanobis fix 95e93c8f is in the reviewed baseline.
Its four uncommitted weighted Minkowski files were integrated as f2ea3c1e
after the new Float32 overflow fixture reproduced eight incorrect labels on
the baseline. The repaired brute metric applies weights after the power,
including zero times infinity, for both linkage and medoid selection.
The native estimator rejects an undefined core with ValueError because a
hierarchy containing NaN cannot supply valid cuts.

The default AffinityPropagation seed previously caused ordinary calls to
raise because the family had required an explicit mutable stream. Commit
b999e7e7 routes the default through the existing process stream and retains
integer and borrowed-stream behavior. Native entropy initialization and the
mutable in-place API remain documented Mojo conventions.

The supplied open implementation PR list was empty. There are no PR diffs to
salvage or administrative dispositions to assign. Tracker #26 can close as a
coverage handoff with the remaining items tracked at their respective owners.

[sklearn]: https://github.com/scikit-learn/scikit-learn/blob/4358542a1bd39af2e7e1cbace8b9fed067473c5b/sklearn/cluster/__init__.py
