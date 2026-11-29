# Public cluster API

The cluster family exposes typed native capabilities for its implemented
estimators and functions. See [family scope](scope.md) for dense storage,
capabilities and validation.

`AffinityPropagation` and `affinity_propagation` are integrated: `EXPORTS.json`,
the family source imports and the live build manifests route both names to
`moxie.cluster._affinity_propagation`. Their former placeholder declarations
have been removed. See the [native API](../algorithms/affinity/docs/api.md).

`SpectralBiclustering` and `SpectralCoclustering` are exported from their
[native bicluster implementations](../algorithms/bicluster/docs/api.md).

`KMeans`, `k_means`, and `kmeans_plusplus` now route to `moxie.cluster._kmeans`
in source exports and assembled manifests. Their placeholder declarations are
removed. See the [KMeans API](../algorithms/kmeans/docs/api.md) for supported
dense behavior, typed parameter/result records, and numerical limits.

`MiniBatchKMeans` routes to `moxie.cluster._mini_batch_kmeans`; its deferred
declaration is removed. See the [MiniBatchKMeans API](../algorithms/minibatch/docs/api.md).

`BisectingKMeans` routes to `moxie.cluster._bisect_k_means` in source exports
and assembled manifests. Its deferred declaration is removed. See the
[dense native API](../algorithms/bisecting/docs/api.md).

`HDBSCAN` routes to `moxie.cluster._hdbscan`. See the
[dense native API](../algorithms/hdbscan/docs/api.md) for fit and cut behavior.

`SpectralClustering` and `spectral_clustering` route to `moxie.cluster._spectral`.
See the [dense native API](../algorithms/spectral/docs/api.md) for affinity,
solver and label-assignment details.

`DBSCAN` and `dbscan` route to `moxie.cluster._dbscan`; their deferred declarations
are removed. See the [dense native API](../algorithms/dbscan/docs/api.md).

`MeanShift`, `mean_shift`, `estimate_bandwidth`, and `get_bin_seeds` route to
`moxie.cluster._mean_shift`; their deferred declarations are removed. See the
[dense native API](../algorithms/mean_shift/docs/api.md) for dtype, RNG and numerical adaptations.

Dense `OPTICS` and its graph, DBSCAN-extraction and Xi-extraction helpers are
implemented in `algorithms/optics` and exported through the family and both
isolated consumers. See the [OPTICS API](../algorithms/optics/docs/api.md) for
metrics, typed sizes/results, Float64 promotion and unsupported capabilities.

`AgglomerativeClustering`, `FeatureAgglomeration`, `linkage_tree`, and `ward_tree`
route to `moxie.cluster._agglomerative`. Their deferred declarations are removed.
See the [dense native API](../algorithms/agglomerative/docs/api.md) for linkage,
tree cuts, feature pooling, typed configuration and unsupported options.

`Birch` routes to `moxie.cluster._birch`; its deferred declaration is removed.
See the [Birch API](../algorithms/birch/docs/api.md) for the CF tree,
integer/None global-clustering configuration, streaming behavior, and native
representations of tree handles and optional labels.

`SpectralCoclustering` routes to `moxie.cluster._spectral_coclustering`. See the
[dense native API](../algorithms/bicluster/docs/api.md) for solver and membership contracts.
