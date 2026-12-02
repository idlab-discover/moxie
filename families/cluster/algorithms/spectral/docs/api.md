# Dense spectral clustering

```mojo
from moxie.cluster import SpectralClustering, spectral_clustering
from moxie.utils._random import RandomState

var model = SpectralClustering(
    3, eigen_solver="dense", affinity="rbf", assign_labels="cluster_qr",
)
var labels = model.fit_predict(X)

var graph_labels = spectral_clustering(
    affinity, n_clusters=3, eigen_solver="dense", random_state=17,
)

var stream = RandomState(17)
var stream_labels = model.fit_predict(X, random_state=stream)
var next_labels = spectral_clustering(affinity, n_clusters=3, random_state=stream)
```

The estimator and function accept Float64 and Float32 NuMojo matrices,
including strided arrays. Use `SpectralClustering[DType.float32]` for Float32
input. Affinity and embedding arithmetic run in Float64, matching sklearn's
input promotion. `affinity="rbf"` uses `gamma=1` by default. Precomputed input
must be square with finite weights. The estimator stores an
independent Float64 `affinity_matrix_` snapshot of the original matrix. The
embedding uses the symmetric average and excludes self-loops from graph
degrees. Fitted diagnostics in `fit_warnings` include asymmetry, disconnected
graphs, and square inputs interpreted as feature matrices.

The default `eigen_solver=None` and explicit `"arpack"` use manifold's
full dense Jacobi factorization with scikit-learn's shift-invert eigenpair
selection. `"dense"` selects eigenpairs in ascending eigenvalue order from
the ordinary graph Laplacian. Both paths validate `eigen_tol` and use the
factorization's fixed convergence criterion. `eigen_tol=None` represents
sklearn's `"auto"`. Explicit `"lobpcg"` and `"amg"` raise. See the
[manifold solver contract](../../../../manifold/docs/spectral.md)
for the spectral selection and storage costs. Nearest-neighbor affinities
raise under the existing sparse-graph deferral. `n_neighbors` is retained
in the constructor.
`n_jobs` does not change native scheduling. `verbose=True` prints the selected
assignment strategy.

Dense feature affinities accept `"rbf"`, `"linear"`, `"poly"`,
`"polynomial"`, `"laplacian"`, `"sigmoid"`, `"cosine"`, `"chi2"` and
`"additive_chi2"`. They use the relevant subset of `gamma`, `degree` and
`coef0`, and filter out extra `kernel_params` entries. The shared normalized
Laplacian accepts signed weights when each vertex has a finite, nonnegative
degree after symmetrizing and excluding self-loops. A zero degree uses unit
scale. Its Laplacian diagonal is zero with `"dense"` and one with the default
or `"arpack"`. Negative degrees raise `ValueError`,
including those produced by additive chi-squared on distinct valid rows.

For `affinity="callable"`, configure exactly one callback.

- `affinity_kernel` implements scikit-learn's pairwise callable convention
  through the native signature
  `def(NDArray[DType.float64], Int, Int, Optional[KernelParameters]) thin raises -> Float64`.
  The integers identify two rows in the borrowed, promoted feature matrix.
  The estimator evaluates each upper-triangle pair once, mirrors its weight,
  and then evaluates every diagonal entry. Each returned weight must be finite.
- `affinity_function` builds the whole graph in one call. Its signature is
  `def(NDArray[DType.float64], Optional[KernelParameters]) thin raises -> NDArray[DType.float64]`.
  Its result must be a finite square matrix with one row and column per
  input sample. The estimator takes a contiguous snapshot and applies the
  same symmetry and degree rules as for a precomputed graph.

Both callbacks receive `kernel_params`. Clear a callback with a named update
such as `model.set_params(affinity="rbf", affinity_kernel=None)`. The pairwise
path reuses kernel ridge's `RowKernel` and `pairwise_callable`, which avoid
allocating individual row arrays.

The embedding retains the first mode and applies sklearn's eigenvector sign
rule. `n_components=None` selects `n_clusters`. The dense solver returns up to
the number of available modes. KMeans uses `n_clusters` and `n_init`. The
`"discretize"` and `"cluster_qr"` assignments instead derive their potential
label count from the embedding width. Labels are Int64 in sample order.
Cluster IDs can be permuted across eigensolvers, and a repeated eigenvalue
can yield a different basis, particularly at the embedding cutoff.
Discretization raises a `LinAlgError` if an embedding row is all zero.
Integer seeds are deterministic within the native implementation. The
`"dense"` eigensolver leaves the RNG stream untouched. The default and
`"arpack"` consume one uniform draw per vertex before label assignment,
matching the reference's initial-vector draw sequence. KMeans and
discretization continue from that position. Integer seeds create a fresh
stream and `None` uses the shared native stream. Pass a mutable `RandomState`
by keyword to `fit`, `fit_predict`, or `spectral_clustering` to advance an
existing stream. The explicit stream takes precedence over the estimator's
configured seed for that call, including seed validation. It leaves the
configuration unchanged. Cluster QR itself uses no random draws.

Affinity callbacks run before the estimator borrows the process stream. A
callback can use `check_random_state()` to draw from that stream. With
`random_state=None`, embedding and assignment continue from the resulting
position after the callback returns.

`fit` and `set_params` return a mutable borrow. `set_params` accepts a
`SpectralClusteringParams` record or keyword updates. `clone` copies only the
configuration, and `fit_predict` returns independent labels. A successful fit
replaces the previous learned state. A failed fit preserves it.
`affinity_matrix_` is optional before fit, `labels_` is initially empty, and
`get_n_features_in()` raises before fit. The estimator exposes the native
pairwise-input capability for precomputed affinities. Dense arrays carry no
column names, and metadata routing is outside the native contract.

The implementation reuses kernel ridge’s dense `pairwise` operation and the manifold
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
affinities compare exactly. Named and callable kernel affinities use relative
tolerance `2e-13` and absolute tolerance `2e-15` for differences in Float64
norm/dot reduction and transcendental evaluation. The named and callable
kernel fixtures for the dense solver use the same independent dense factorization as noisy moons.
They exercise both input dtypes, negative-stride views, all three assignment
methods, and nondefault `gamma`, `degree` and `coef0`. The row callback
fixture uses the default eigensolver and compares directly against scikit-learn.
Its order-dependent weight tests upper-triangle evaluation and mirroring.
The native contracts also check callback switching, unfitted clones, and
preservation of fitted state when a callback returns NaN.
Signed fixtures cover linear and cosine kernels, a precomputed graph with
zero degree from cancellation, and rejection when normalization would
take the square root of a negative degree.
Default and explicit `"arpack"` fits compare directly against the pinned
iterative ARPACK path for blobs, moons, and signed and asymmetric graphs.
Borrowed-stream checks compare partitions and the next random word after each
of two successive calls, for both dtypes and all three assignment methods.
Callback-stream checks also compare learned affinities at relative tolerance
`2e-15` for Float64 arithmetic and decimal output. They exercise a pairwise
callback sharing the process stream with the estimator across consecutive fits.

The [overlapping circles notebook](../../../../../notebooks/cluster/plot_segmentation_toy.ipynb)
builds masked pixel affinities in Mojo and checks the two- and four-circle
segmentations against pinned scikit-learn ARPACK. It uses a 30 × 30 image
grid to keep the dense eigensolve practical. Run just this notebook with
`pixi run -e notebooks notebooks notebooks/cluster/plot_segmentation_toy.ipynb`.
