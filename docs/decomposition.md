# Decomposition (`moxie.decomposition`, mirrors `sklearn.decomposition`)

All 20 public names of `sklearn.decomposition` are implemented natively in Mojo
for dense, finite, rank-two NuMojo arrays. Estimators take a compile-time dtype
parameter, `DType.float32` or `DType.float64` (default), and keep that dtype
for inputs, outputs and most learned arrays. Strided views are accepted.
Sparse storage is not supported anywhere in the module. Typed `<Name>Params`
records, `<Name>Result` records for the functional APIs, and the capability
traits `DecompositionTransformer`, `InvertibleDecomposition` and
`IncrementalDecomposition` are exported alongside the estimators.

## Public API

| Name | Status | Key notes |
| --- | --- | --- |
| `PCA` | implemented | Solvers `full`, `covariance_eigh`, `arpack` (exact dense), `randomized`, `auto`; int/fraction/`"mle"`/all ranks; whitening; covariance, precision, `score_samples`, `score`. |
| `IncrementalPCA` | implemented | `fit`, `partial_fit`, whitening, inverse, covariance/precision; running mean/variance stored in Float64. |
| `TruncatedSVD` | implemented | `randomized` and `arpack` (exact dense); uncentered; dense input only (no sparse LSA). |
| `FactorAnalysis` | implemented | SVD-based EM, `svd_method="lapack"` (native exact SVD) or `"randomized"`, varimax/quartimax, scores; learned arrays always Float64. |
| `FastICA` | implemented | `parallel`/`deflation`, `logcosh`/`exp`/`cube`, all three `whiten` modes, `whiten_solver` `svd`/`eigh`; no callable `fun`. |
| `fastica` | implemented | Returns `FastICAResult` (`K`, `W`, `S`, `X_mean`, `n_iter`, `fit_warnings`). |
| `KernelPCA` | implemented | Kernels linear/poly/rbf/sigmoid/cosine/precomputed; `dense`/`arpack`/`auto` share one exact eigensolver, plus `randomized`; learned inverse map. No callable kernels; `copy_X=False` raises. |
| `NMF` | implemented | `cd` (Frobenius) and `mu` (any beta loss); all inits including custom `W`/`H`; `fit_warnings`. |
| `MiniBatchNMF` | implemented | Online MU, `partial_fit`, fresh restarts, early stopping. |
| `non_negative_factorization` | implemented | Returns `NMFResult` (`W`, `H`, `n_iter`, `fit_warnings`); supports `update_H=False`. |
| `LatentDirichletAllocation` | implemented | Batch/online variational Bayes, `partial_fit`, `score`, `perplexity`. Only `n_jobs=None`/`1`. |
| `SparseCoder` | implemented | `omp` (default), `threshold`, `lasso_cd`, `lars`, `lasso_lars`; `split_sign`; usable before `fit`. |
| `sparse_encode` | implemented | Same five algorithms, default `lasso_lars`; runs serially for every `n_jobs`. |
| `DictionaryLearning` | implemented | Batch LARS/CD, positive constraints, warm start, five transform algorithms, typed callback. |
| `dict_learning` | implemented | Returns `DictionaryLearningResult` (`code`, `dictionary`, `errors`, `n_iter`). |
| `MiniBatchDictionaryLearning` | implemented | `fit`/`partial_fit`, early stopping, resumable statistics and RNG. |
| `dict_learning_online` | implemented | Returns `OnlineDictionaryLearningResult` (`dictionary`, optional `code`). |
| `SparsePCA` | implemented | LARS/CD loadings, `U_init`/`V_init` warm start, ridge transform, inverse. |
| `MiniBatchSparsePCA` | implemented | Online LARS/CD loadings with typed callback. No `partial_fit` (none in sklearn either). |
| `randomized_svd` | implemented | Native `gesdd` (one-sided Jacobi) and `gesvd` (Golub-Kahan) drivers; returns `SVDResult` (`U`, `singular_values`, `Vt`). |

## Usage

```mojo
from moxie.decomposition import PCA

var model = PCA(n_components=2, whiten=True)
var projected = model.fit_transform(X)
var restored = model.inverse_transform(projected)
var variance = model.explained_variance_.value()
```

Every estimator in the table has a model-file schema in
`moxie.decomposition_serialization` named `<Estimator>Schema` (see
[serialization](serialization.md)). Incremental estimators resume training
after loading:

```mojo
from moxie.decomposition import IncrementalPCA
from moxie.decomposition_serialization import IncrementalPCASchema
from moxie.serialization import save_model, load_model

var model = IncrementalPCA[DType.float32](2)
_ = model.partial_fit(first_batch)
save_model[IncrementalPCASchema[DType.float32]](model, "projection.moxie")
var restored = load_model[IncrementalPCASchema[DType.float32]]("projection.moxie")
_ = restored.partial_fit(next_batch)
```

## Differences from scikit-learn

- Alternatives that sklearn expresses with mixed Python types use typed
  variants: PCA `n_components` (int, `Float64` fraction, `"mle"`, `NoneType()`),
  NMF `n_components`/`beta_loss`/`alpha_H`, FastICA `whiten`. Write fractions
  explicitly, for example `PCA(Float64(0.95))`.
- Learned arrays are `Optional[NDArray]` fields, empty before fit; read them
  with `.value()`. `fit`, `partial_fit` and `set_params` mutate in place and
  return a mutable borrow. `clone` copies configuration only; Mojo `copy()`
  returns an independent fitted model. See [interfaces](interfaces.md).
- PCA, IncrementalPCA and FactorAnalysis accept `copy=` in the constructor and
  named `set_params`, but the field is `copy_input` because Mojo reserves
  `copy()`. `copy=False` requires the explicit mutable entry points
  (`fit_inplace`, `fit_transform_inplace`, IncrementalPCA `partial_fit_inplace`);
  the borrowed-input methods raise. FastICA uses `transform_inplace` for
  sklearn's `transform(X, copy=False)`.
- `random_state` is an integer or `None`. An integer reproduces sklearn's
  legacy NumPy draws; `None` uses Moxie's native entropy stream, not NumPy's
  global state. `randomized_svd` also accepts a borrowed mutable
  `RandomState`. Python `RandomState` objects are not accepted.
- Python warnings are replaced by `fit_warnings` lists of `FitWarning` records
  (FactorAnalysis, FastICA, NMF, MiniBatchNMF, the functional results).
  Successful fits replace the list, failed fits keep it, clones start empty.
- Callbacks in the dictionary and SparsePCA estimators are thin Mojo functions
  with fixed arguments instead of sklearn's locals dictionary. Clear the
  callback before saving a model and reattach it after loading.
- Named inputs: PCA, IncrementalPCA, TruncatedSVD, FactorAnalysis, FastICA,
  KernelPCA and LatentDirichletAllocation accept a numeric
  `ColumnTable[dtype]` and record `feature_names_in_`. Mixing tables and arrays
  matches columns by position without sklearn's warning. The other estimators
  take arrays only.
- `verbose` is accepted everywhere but only the dictionary learners print
  native progress. `set_output` supports only `"default"`; pandas/polars
  output, metadata routing and parameter dictionaries are not available.
- Dtype retention differs where sklearn promotes to Float64: IncrementalPCA
  spectra and projections stay Float32 across batches, FastICA with an
  explicit `w_init` stays Float32, and `split_sign` codes and padded
  dictionary factors keep the estimator dtype.
- LDA `perplexity` keeps the fitted feature metadata; sklearn resets it.

## Known gaps and numerical limits

- No sparse input or output for any estimator or `randomized_svd`; nothing is
  densified implicitly.
- No LAPACK, ARPACK or Lanczos: `arpack` solvers compute exact leading
  factors with the native SVD/eigensolver, so `tol` and `max_iter` are
  validated but do not drive iterations. `svd_method="lapack"` and the
  `gesdd`/`gesvd` driver names select native algorithms that agree with SciPy
  to rounding, not bit for bit.
- Repeated or zero singular values/eigenvalues define a subspace; individual
  vectors can differ from sklearn even when the subspace matches.
- PCA: a fractional `n_components` within rounding of 1 selects all
  components (sklearn runs one past the end); `get_precision` inverts the
  covariance directly, so degenerate fits can score `-inf` where sklearn
  returns a huge finite value; singular precision raises; `tol=inf` is
  rejected.
- IncrementalPCA: `fit` with fewer samples than `n_components` raises (sklearn
  leaves inconsistent state). `check_input=False` keeps shape/finite checks.
- KernelPCA: inverse fitting raises on non-positive-definite systems (no
  minimum-norm fallback); significantly negative eigenvalues raise.
- FastICA: `whiten=False` requires `n_samples >= n_features`.
- NMF: at automatic rank, mismatched custom `W`/`H` raise during validation.
  The named `set_params` overloads cover a subset of settings; use the typed
  record for the rest.
- LDA: `n_jobs` other than `None`/`1` raises, because sklearn's parallel
  partitioning changes RNG consumption.
- Sparse coding: `copy_cov=False` still treats the covariance as read only;
  OMP stops silently on a dependent atom; LARS/Lasso LARS skip rejected
  Cholesky pivots and CD returns the last iterate at `max_iter`, all without
  sklearn's warnings. Codes for one sample stay rank two. Near degenerate
  path events, rounding can change which atom is selected.
- SparsePCA ridge transform with zero `ridge_alpha` uses a minimum-norm
  least-squares solve; nearly rank-deficient designs can differ from sklearn.
- The kernels favour correctness over speed and make extra copies; no
  performance parity with LAPACK-backed sklearn is claimed.

## Internal structure

- `families/decomposition/src/moxie/decomposition/`: one module per
  estimator group (`_pca.mojo`, `_nmf.mojo`, `_dictionary.mojo`, ...) plus
  `_matrix.mojo` and `_contracts.mojo` helpers; persistence in
  `families/decomposition/src/moxie/decomposition_serialization.mojo`.
- `families/decomposition/shared/svd_engine/`: `randomized_svd` and private
  `dense_svd`, `golub_kahan_svd`, `truncated_svd`, `symmetric_eigh`,
  `qr_basis`, `randomized_range_finder`, `svd_flip`, `center_matrix`, used by
  the PCA/SVD/FA/ICA/dictionary estimators.
- `families/decomposition/shared/sparse_coding/`: `SparseCoder` and
  `sparse_encode`, reusing the linear-model Gram CD, OMP and LARS solvers.
- KernelPCA takes its kernels from the KernelRidge owner and its eigensolver
  from the shared linear algebra code (see [linalg](linalg.md)).
- PCA and IncrementalPCA have a second type parameter `Backend`
  (`RuntimePCABackend` by default). An opt-in, compile-time-shaped Numax
  backend lives in `families/decomposition/backends/numax/moxie_numax/`; it is
  not part of the root build and has no model-file schema.

## Notebooks

- [plot_pca_iris](../notebooks/decomposition/plot_pca_iris.ipynb)
- [plot_incremental_pca](../notebooks/decomposition/plot_incremental_pca.ipynb)
- [plot_kernel_pca](../notebooks/decomposition/plot_kernel_pca.ipynb)
- [plot_ica_blind_source_separation](../notebooks/decomposition/plot_ica_blind_source_separation.ipynb)
