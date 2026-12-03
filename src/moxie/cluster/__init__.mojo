"""Dense clustering and biclustering estimators and their contracts."""

from moxie.cluster._affinity_propagation import (
    affinity_propagation,
    AffinityPropagation,
)
from moxie.cluster._agglomerative import (
    AgglomerativeClustering,
    FeatureAgglomeration,
    FeaturePooling,
    linkage_tree,
    ward_tree,
)
from moxie.cluster._base import (
    Biclusterer,
    ClusterDistanceTransformer,
    Clusterer,
    IncrementalClusterer,
    PredictiveClusterer,
)
from moxie.cluster._birch import (
    Birch,
)
from moxie.cluster._bisect_k_means import (
    BisectingKMeans,
)
from moxie.cluster._dbscan import (
    DBSCAN,
    dbscan,
)
from moxie.cluster._hdbscan import (
    HDBSCAN,
)
from moxie.cluster._kmeans import (
    k_means,
    KMeans,
    kmeans_plusplus,
)
from moxie.cluster._kmeans_serialization import (
    KMeansSchema,
)
from moxie.cluster._mean_shift import (
    estimate_bandwidth,
    get_bin_seeds,
    mean_shift,
    MeanShift,
)
from moxie.cluster._mini_batch_kmeans import (
    MiniBatchKMeans,
)
from moxie.cluster._mini_batch_serialization import (
    MiniBatchKMeansSchema,
)
from moxie.cluster._optics import (
    cluster_optics_dbscan,
    cluster_optics_xi,
    compute_optics_graph,
    OPTICS,
)
from moxie.cluster._spectral import (
    spectral_clustering,
    SpectralClustering,
    SpectralClusteringParams,
)
from moxie.cluster._spectral_biclustering import (
    BiclusterCount,
    SpectralBiclustering,
    SpectralBiclusteringParams,
)
from moxie.cluster._spectral_coclustering import (
    SpectralCoclustering,
    SpectralCoclusteringParams,
)
