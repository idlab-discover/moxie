"""scikit-learn k-means reference namespace shared by the KMeans, bisecting and minibatch tests."""
import sklearn.cluster._kmeans as kmeans
from threadpoolctl import threadpool_limits


def load():
    """Return the live ``sklearn.cluster._kmeans`` namespace.

    It holds the estimators, the Python helpers (``kmeans_plusplus``,
    ``_labels_inertia``, ``_kmeans_single_lloyd``...) and the Cython kernels they
    import (``_inertia_dense``...). OpenMP is limited to one thread so the chunked
    reductions follow the same order as the single-threaded native drivers.
    """
    threadpool_limits(limits=1, user_api='openmp')
    return vars(kmeans)
