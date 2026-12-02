# Dense spectral biclustering

## SpectralCoclustering

`SpectralCoclustering[dtype = DType.float64]` implements Dhillon's bipartite
spectral co-clustering for dense Float32 and Float64 NuMojo arrays. It shifts
negative values before normalizing by row and column degrees. It projects
both axes into a shared singular-vector space and fits KMeans or
MiniBatchKMeans there. See [Dhillon's multipartition algorithm](https://www.cs.utexas.edu/~inderjit/public_papers/kdd_bipartite.pdf)
and the [pinned sklearn implementation](https://github.com/scikit-learn/scikit-learn/blob/4358542a1bd39af2e7e1cbace8b9fed067473c5b/sklearn/cluster/_bicluster.py).

```mojo
from moxie.cluster import SpectralCoclustering

var model = SpectralCoclustering(n_clusters=3, random_state=0)
_ = model.fit(X)
var memberships = model.biclusters_()
var selected = model.get_submatrix(0, X)
```

- Fit accepts strided arrays and computes in Float64, matching sklearn's
  conversion before normalization. `get_submatrix` retains the input dtype
  and returns an owned selection. `get_indices` returns two Int64 vectors
  in ascending input order. Cluster indices accept negatives from the end.
- `rows_` and `columns_` are Boolean arrays shaped `(n_clusters, n_rows)`
  and `(n_clusters, n_columns)`. `row_labels_` and `column_labels_` are
  Int64 vectors, and `n_features_in_` is the fitted column count. The native
  `biclusters_()` method returns independent copies of the two masks.
  Dense arrays carry no input feature names.
- `get_params` and `set_params` use `SpectralCoclusteringParams` or the
  named setter. `init` accepts the existing typed `KMeansInit[.float64]`,
  including a string or explicit Float64 centers in the projected space.
  Fit ignores `y`. Clone retains configuration and starts unfitted.
- An integer `random_state` restarts the generator separately for randomized
  SVD and centroid fitting. The default borrows the shared stream. The
  `fit(X, random_state=stream)` overload borrows an explicit mutable
  `moxie.utils._random.RandomState` for both stages.
- `svd_method="randomized"` uses the native decomposition engine and treats
  `n_svd_vecs` as the oversampling count. The `"arpack"` option uses the
  decomposition owner's deterministic dense Golub–Kahan SVD, with the pinned
  SciPy singular-vector order and rank constraints. For this dense solver
  `n_svd_vecs` is validated as `k < n_svd_vecs < min(X.shape)` for requested
  SVD rank `k`. It has no effect on the solver's workspace. Sign and basis
  choices can change results in tied singular subspaces or when the
  projected points are indistinguishable to rounding precision.
- Fit requires at least one retained singular component. It rejects
  nonfinite input and row or column sums that are zero or overflow after
  shifting. Bicluster queries raise before fitting. Sparse
  input follows the cluster family's existing sparsity scope.

## SpectralBiclustering

`SpectralBiclustering[dtype = DType.float64]` finds independent row and column
partitions and returns their Cartesian product. It implements the `"bistochastic"`
(default), `"scale"` and `"log"` normalizations, ranks singular vectors by
how well KMeans or MiniBatchKMeans approximates them with piecewise constant
vectors, and fits each partition on a projection of the original data.
See [Kluger et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC430175/).

```mojo
from moxie.cluster import SpectralBiclustering

var model = SpectralBiclustering(n_clusters=(4, 3), method="log", random_state=0)
_ = model.fit(X)
var memberships = model.biclusters_()
var selected = model.get_submatrix(-1, X)
```

- `n_clusters` accepts an integer for a square checkerboard or a tuple
  `(n_row_clusters, n_column_clusters)` via `BiclusterCount`. Read it from
  `SpectralBiclusteringParams` with variant indexing such as `params.n_clusters[Int]`.
  Pass a `BiclusterCount` to the named setter, for example
  `model.set_params(n_clusters=BiclusterCount((2, 3)))`.
- `rows_` and `columns_` hold Boolean membership masks with one entry per
  row/column cluster pair in row-major order. Labels are independent Int64
  vectors. Query indexing, ownership, input dtypes, ignored target, and fitted
  state follow `SpectralCoclustering`.
- `n_components` (default 6) bounds the singular vectors considered on each axis.
  The two scale methods request one extra vector and discard the first vector
  in the solver's order. `n_best` (default 3) selects at most that many vectors
  for each projection. The randomized solver can return fewer vectors for small
  matrices, so fit uses the vectors actually available. Fit requires a retained
  component and finite data. Scale and bistochastic methods also require finite,
  positive row and column sums after shifting.
- The same `KMeansInit[.float64]` is passed to each fit. Explicit centers must
  match each of the one-dimensional piecewise fits and both final projected
  fits, which requires identical partition counts and one selected vector per
  axis. A seed restarts each fit and randomized SVD. The shared or explicitly
  borrowed RNG advances through SVD and the subsequent fits in order.
- Both SVD modes use the same native solvers as `SpectralCoclustering`, including
  the dense Golub–Kahan implementation and workspace behavior for `"arpack"`.
  Choices of basis, sign and roundoff can affect results for tied singular vectors
  or small margins in the piecewise fit.

## Validation

Run `python -B families/cluster/tools/check.py spectral-biclustering` from
the repository root with the locked Mojo executables on `PATH` and the
compiled pinned sklearn on `PYTHONPATH`. It compiles both public estimators
in the integrated namespace and both isolated consumers. The parity runner
checks exact labels up to independent row/column permutations for biclustering
and a common permutation for co-clustering. It checks masks, selected indices,
and submatrix shapes exactly. Selected values use a relative tolerance of
2e-15 for text transport. Both 300-by-300 reference gallery fixtures are
checked against pinned sklearn and their known memberships using sklearn's
`consensus_score` in the Python oracle.
