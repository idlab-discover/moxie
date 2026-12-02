# Manifold learning (`moxie.manifold`, mirrors `sklearn.manifold`)

All ten public `sklearn.manifold` names have dense pure-Mojo implementations:
t-SNE (exact and Barnes–Hut), Isomap, metric and non-metric MDS / SMACOF,
ClassicalMDS, locally linear embedding (standard, modified, Hessian, LTSA),
spectral embedding and `trustworthiness`. Inputs are finite, nonempty rank-two
CPU NuMojo `NDArray`s of `DType.float32` or `DType.float64` (strided views
accepted); each estimator takes the input dtype as its first type parameter
(default Float64), e.g. `Isomap[DType.float32]`. Sparse inputs, sparse
neighbor graphs and sparse/iterative eigensolvers are not supported.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `TSNE` | implemented | `method="barnes_hut"` (1–3 output dims) or `"exact"`; PCA / random / array `init`; dense precomputed input; many named metrics via `TSNEMetricParams`, native callable metric. Default output Float32; `TSNE[in_dtype, DType.float64]` keeps Float64. |
| `Isomap` | implemented | k-NN or radius neighborhoods, `path_method` FW / D / auto, disconnected-graph repair, dense precomputed distances, held-out `transform`, `reconstruction_error()`. |
| `MDS` | implemented | Metric and non-metric SMACOF, random / `"classical_mds"` / explicit init, restarts with native workers, `normalized_stress`. No out-of-sample transform. |
| `smacof` | implemented | Returns `SMACOFResult` (`embedding`, `stress`, `n_iter: Optional[Int]`, `fit_warnings`). |
| `ClassicalMDS` | implemented | Euclidean, sqeuclidean, Manhattan, Chebyshev, cosine, Minkowski (`p` only) and precomputed. Coordinates and eigenvalues are Float64. No `transform`. |
| `LocallyLinearEmbedding` | partial | All four methods with held-out `transform`. `eigen_solver="arpack"` raises; `"auto"` always uses the dense solver. |
| `locally_linear_embedding` | partial | Array or fitted `NearestNeighbors` input; returns `LocallyLinearEmbeddingResult` (`embedding`, `reconstruction_error`). Same solver limits. |
| `SpectralEmbedding` | partial | `affinity="rbf"`, `"precomputed"` or `"callable"` (native function). Default `"nearest_neighbors"` and `"precomputed_nearest_neighbors"` raise; `"lobpcg"` / `"amg"` raise; no `n_neighbors_`. |
| `spectral_embedding` | partial | Dense normalized / unnormalized Laplacian, `drop_first`. Same solver limits; returns coordinates only (no warning record). |
| `trustworthiness` | partial | Float64 score; metrics euclidean / l2, sqeuclidean, manhattan / cityblock / l1, cosine, precomputed. Other metrics and callables are not supported. |

Mojo-only exports: `EmbeddingEstimator`, `OutOfSampleEmbedding` (traits);
parameter records `TSNEParams`, `TSNEMetricParams`, `IsomapParams`,
`MDSParams`, `MDSMetric`, `MDSMetricParams`, `NormalizedStress`,
`LocallyLinearEmbeddingParams`, `SpectralEmbeddingParams`; result records
`SMACOFResult`, `LocallyLinearEmbeddingResult`.

## Usage

```mojo
from moxie.manifold import TSNE, Isomap, ClassicalMDS, trustworthiness

var tsne = TSNE[DType.float64](perplexity=20, random_state=7)
var embedding = tsne.fit_transform(X)
print(tsne.kl_divergence_, tsne.n_iter_)

var iso = Isomap(n_neighbors=5, n_components=2)
var coordinates = iso.fit_transform(X)
var projected = iso.transform(held_out)

var cmds = ClassicalMDS[DType.float64](n_components=2)
var cmds_coords = cmds.fit_transform(X)
var score = trustworthiness(X, cmds_coords, n_neighbors=5)
```

```mojo
from moxie.manifold import MDS, smacof

var model = MDS(init="classical_mds", metric_mds=False)
var embedding = model.fit_transform(X)
var result = smacof(D, metric=False, init=embedding, return_n_iter=True)
print(result.stress, result.n_iter.value())
```

## Differences from scikit-learn

- `fit` and `set_params` mutate in place and return a mutable borrow.
  `get_params()` returns a typed record; the record (not keyword updates) is
  how to reset optional fields to `None`. `clone` copies configuration only.
  See [interfaces](interfaces.md).
- Learned arrays are `Optional` until fit (read with `.value()`); successful
  refits replace them, failed fits keep the previous state.
- Warnings are recorded as `FitWarning` records in `fit_warnings` (MDS, TSNE,
  Isomap, SpectralEmbedding, `SMACOFResult`) instead of Python warnings.
  Errors are Mojo `Error`s with sklearn-style prefixes.
- Callables are native Mojo functions with fixed signatures: TSNE
  `TSNEMetricParams(distance=f)` with
  `def(NDArray[dtype], Int, NDArray[dtype], Int) thin raises -> Float64`;
  SpectralEmbedding `affinity_function` with
  `def(NDArray[dtype]) thin raises -> NDArray[dtype]`. Python callables are
  not supported. Metric options are typed records (`TSNEMetricParams`,
  `MDSMetricParams`, Isomap's `Metric[dtype]` from `moxie.neighbors`), not
  dictionaries; ClassicalMDS uses `Dict[String, Float64]` with only `p`.
- `random_state` is an optional Int (MT19937 stream, NumPy-compatible draws
  for seeds); NumPy `RandomState` objects are not accepted.
- No `feature_names_in_`; Isomap, LLE and TSNE provide
  `get_feature_names_out` and array-only `set_output`. Metadata routing is
  not provided (TSNE's `get_metadata_routing` raises).
- Dtypes: TSNE coordinates default to Float32 for both input dtypes; LLE and
  ClassicalMDS / MDS coordinates are Float64; stored dissimilarity matrices
  keep the input dtype even where SciPy promotes Float32.
- `n_jobs` uses native MAX CPU workers (negative counts from logical cores)
  where sklearn parallelizes; LLE's neighbor query and t-SNE's optimizer run
  serially.
- Ties (neighbor cutoffs, trustworthiness ranks, graph repair) resolve by
  sample index; sklearn's unstable sorts can choose differently.
- ClassicalMDS, MDS (precomputed) and TSNE (precomputed) advertise the shared
  pairwise-input capability; Isomap keeps sklearn's non-pairwise tag.
  `make_pipeline(StandardScaler(), ClassicalMDS())` supports `fit` and
  `fit_transform`.

## Known gaps and numerical limits

- Sparse input, sparse graphs, `kneighbors_graph`-style affinities and
  graph-returning APIs are not implemented and are never densified implicitly.
- No ARPACK / LOBPCG / AMG: LLE `"auto"` and spectral default / `"arpack"`
  use a full dense eigendecomposition (quadratic memory, deterministic). The
  spectral ARPACK setting still selects modes nearest sklearn's `-1e-5` shift
  and consumes the same RNG draws; `tol`, `max_iter` and `eigen_tol` do not
  have ARPACK semantics. Eigenvector signs and bases of repeated eigenvalues can
  differ from sklearn.
- Isomap's KernelPCA uses the decomposition family's dense exact solve for all
  `eigen_solver` settings. Its Float32 `reconstruction_error()` can differ
  slightly because it avoids sklearn's cancellation-prone formula.
- TSNE: Barnes–Hut requires explicit `V` for `seuclidean` and `VI` (or `V`)
  for `mahalanobis`; some metric/weight combinations are rejected by one method
  but not the other; zero-variance PCA initialization raises; precomputed
  input needs random or array init. Tree forces use Float32, and reduction
  order differs from sklearn, so fitted coordinates agree only to rounding.
- MDS non-metric fits raise when disparity normalization is undefined (no
  usable observed constraints).
- ClassicalMDS returns NaN coordinates for negative eigenvalues
  (non-Euclidean dissimilarities), as in sklearn.
- Normalized spectral Laplacians with negative degrees raise.
- No persistence schemas for this family.

## Internal structure

Code lives in `families/manifold/src/moxie/manifold/`: `_t_sne.mojo` and
`_barnes_hut_tsne.mojo` (TSNE, trustworthiness), `_isomap.mojo`,
`_mds.mojo` / `_smacof.mojo`, `_classical_mds.mojo`,
`_locally_linear.mojo` / `_lle_reconstruction.mojo`,
`_spectral_embedding.mojo` (also reused by `moxie.cluster` spectral
clustering) and `_plumbing.mojo` / `_base.mojo` (shared contracts). Neighbor
queries come from `moxie.neighbors`, PCA / KernelPCA from
`moxie.decomposition`, and eigensolvers from `moxie._linalg` (see
[linalg](linalg.md)).

## Notebooks

- [plot_lle_digits.ipynb](../notebooks/manifold/plot_lle_digits.ipynb)
