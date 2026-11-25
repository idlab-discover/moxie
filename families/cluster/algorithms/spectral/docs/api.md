# Dense spectral clustering

```mojo
from moxie.cluster import SpectralClustering, spectral_clustering

var model = SpectralClustering(
    3, eigen_solver="dense", affinity="rbf", assign_labels="cluster_qr",
)
var labels = model.fit_predict(X)

var graph_labels = spectral_clustering(
    affinity, n_clusters=3, eigen_solver="dense", random_state=17,
)
```

The estimator and function accept Float64 and Float32 NuMojo matrices,
including strided arrays. Use `SpectralClustering[DType.float32]` for Float32
input. Affinity and embedding arithmetic run in Float64, matching sklearn's
input promotion. `affinity="rbf"` uses `gamma=1` by default. Precomputed input
must be square with finite nonnegative weights. The estimator stores an
independent Float64 `affinity_matrix_` snapshot of the original matrix. The
embedding uses the symmetric average and excludes self-loops from graph
degrees. Fitted diagnostics in `fit_warnings` include asymmetry, disconnected
graphs, and square inputs interpreted as feature matrices.

Choose `eigen_solver="dense"` to use manifold's deterministic Jacobi
eigensolver. The sklearn default `None` selects ARPACK and raises in Moxie, as
do explicit `"arpack"`, `"lobpcg"` and `"amg"`. `eigen_tol=None` represents
sklearn's `"auto"`. The dense solver validates numeric tolerances and uses its
own convergence criterion. Nearest-neighbor affinities raise under the
existing sparse-graph deferral. This implementation accepts `"rbf"` and
`"precomputed"`. Neither uses `degree`, `coef0`, `kernel_params` or
`n_neighbors`, which are kept in the constructor and parameter record.
`n_jobs` does not change native scheduling. `verbose=True` prints the selected
assignment strategy.

The embedding retains the first mode and applies sklearn's eigenvector sign
rule. `n_components=None` selects `n_clusters`. The dense solver returns up to
the number of available modes. KMeans uses `n_clusters` and `n_init`. The
`"discretize"` and `"cluster_qr"` assignments instead derive their potential
label count from the embedding width. Labels are Int64 in sample order.
Cluster IDs can be permuted across eigensolvers, and a repeated eigenvalue
can yield a different basis, particularly at the embedding cutoff.
Discretization raises a `LinAlgError` if an embedding row is all zero.
Integer
seeds are deterministic within the native implementation. The dense
eigensolver leaves the RNG stream untouched. KMeans and discretization
consume a fresh stream for integer seeds, the shared native stream for
`None`, or a borrowed stream via the explicit `fit` overload. Cluster QR uses
no random draws.

`fit` and `set_params` return a mutable borrow. `set_params` accepts a
`SpectralClusteringParams` record or keyword updates. `clone` copies only the
configuration, and `fit_predict` returns independent labels. A successful fit
replaces the previous learned state. A failed fit preserves it.
`affinity_matrix_` is optional before fit, `labels_` is initially empty, and
`get_n_features_in()` raises before fit. The estimator exposes the native
pairwise-input capability for precomputed affinities. Dense arrays carry no
column names, and metadata routing is outside the native contract.

The implementation reuses the kernel-ridge RBF kernel and the manifold
Laplacian and eigensolver. Cluster QR uses mojo-linalg's column-pivoted
`qr` and `svd`. Discretization uses the same `svd` and NuMojo rank-two
matrix products. The row maximum scan avoids materializing absolute scores
for QR and keeps first-index tie behavior. NuMojo's axis `argmax` constructs
a per-row iterator and catches errors within the parallel callback. Numax's
axis `argmax` copies input to host storage for the current dispatch.
Accumulating the rotation cross-product by label avoids materializing the
one-hot partition matrix. Numax's Array QR does not pivot and its Array
and Tensor SVD interfaces require compile-time dimensions.

Run the scoped check from the repository root with the locked environment.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B families/cluster/tools/check.py spectral
```

The check compiles the public surface with contraction disabled, exercises
lifecycle and ownership across the root assembly and two isolated consumers,
and runs the pinned scikit-learn differential driver. It compares pairwise
cluster membership exactly to account for arbitrary label IDs. The regular
fixtures use sklearn's dense LAPACK fallback. Noisy moons uses an independent
SciPy dense factorization with sklearn's affinity and assignment code so the
two RNG streams start assignment at the same point. Precomputed
affinities compare exactly. RBF affinities use relative tolerance `2e-13` and
absolute tolerance `2e-15` for the different Float64 norm/dot reduction order.
