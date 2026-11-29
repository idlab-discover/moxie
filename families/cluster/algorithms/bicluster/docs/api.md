# Dense SpectralCoclustering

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
  `moxie._random.RandomState` for both stages.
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

Run `python -B families/cluster/tools/check.py spectral-coclustering` from the
repository root with the locked Mojo executables on `PATH` and the compiled
pinned sklearn on `PYTHONPATH`. It compiles the public driver in the integrated
namespace and both isolated consumers. The parity driver compares paired
partitions after one shared permutation of label IDs and checks masks,
indices and selection shapes exactly. Selected values are compared with a
relative tolerance of 2e-15 for text transport. The checks include the
reference gallery's shuffled 300-by-300 dataset.
