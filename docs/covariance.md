# Covariance (`moxie.covariance`, mirrors `sklearn.covariance`)

All 16 public `sklearn.covariance` names have native dense implementations:
empirical and fixed shrinkage covariance, Ledoit-Wolf and OAS adaptive
shrinkage, robust covariance (MinCovDet, EllipticEnvelope, FastMCD) and
graphical lasso with cross-validation. Inputs are dense CPU NuMojo
`NDArray[dtype]` with a static `dtype` of `DType.float32` or `DType.float64`
(default Float64). Every estimator is generic over that dtype, e.g.
`LedoitWolf[DType.float32]()`. Sparse input is not supported.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `EmpiricalCovariance` | implemented | `store_precision=True`, `assume_centered=False`. MLE divisor n; precision via `pinvh`. |
| `ShrunkCovariance` | implemented | Adds `shrinkage=0.1`. |
| `LedoitWolf` | implemented | Adds `block_size=1000` (only partitions the Gram accumulation); `shrinkage_()`. |
| `OAS` | implemented | `shrinkage_()`. Float32 overflow behaves like the reference intermediates. |
| `MinCovDet` | implemented | `support_fraction=None`, `random_state=None`. Raw, corrected and reweighted state, Bool support masks, squared distances. |
| `EllipticEnvelope` | implemented | Adds `contamination=0.1`, `offset_()`. `fit_predict`, `predict` (Int64 +1/-1), `decision_function`, `score_samples`, weighted accuracy `score`. |
| `GraphicalLasso` | implemented | `mode="cd"` or `"lars"`, `covariance=None` or `"precomputed"`, alpha zero, `costs_()`, `n_iter_()`. Computes in Float64. |
| `GraphicalLassoCV` | implemented | `alphas=4`, `n_refinements=4`, `cv=None` (5-fold KFold), `n_jobs=None`. Typed `alpha_()` and `cv_results_()`. |
| `empirical_covariance` | implemented | Rank-1 input is one sample; output keeps input dtype. |
| `shrunk_covariance` | implemented | Accepts `(..., p, p)` batches. |
| `ledoit_wolf` | implemented | Returns `Tuple[NDArray[dtype], Float64]`. |
| `ledoit_wolf_shrinkage` | implemented | Returns the Float64 coefficient. |
| `oas` | implemented | Returns `Tuple[NDArray[dtype], Float64]`. |
| `log_likelihood` | partial | Rank-2 operands only (broadcastable `(1, p)`, `(p, 1)`, `(1, 1)` with square precision); no vector or higher-rank broadcasting. |
| `fast_mcd` | implemented | Returns `FastMCDResult[dtype]`; integer seed, `None`, or caller-owned `RandomState`; optional native `cov_computation_method` callable. |
| `graphical_lasso` | implemented | Returns `GraphicalLassoResult` (Float64 covariance, precision, costs, n_iter always present). |

Mojo-only exports: `CovarianceEstimator` and `RobustCovarianceDetector`
(shared capability traits), and one persistence schema per estimator
(`EmpiricalCovarianceSchema`, `ShrunkCovarianceSchema`, `LedoitWolfSchema`,
`OASSchema`, `MinCovDetSchema`, `EllipticEnvelopeSchema`,
`GraphicalLassoSchema`, `GraphicalLassoCVSchema`).

Shared methods on all estimators: `location_()`, `covariance_()`,
`precision_()` (Optional; `None` when `store_precision=False`),
`n_features_in_()`, `get_precision()`, `mahalanobis(X)` (squared distances),
`error_norm(comp_cov, norm="frobenius", scaling=True, squared=True)` and,
except EllipticEnvelope, `score(X)` as mean Gaussian log-likelihood. Robust
estimators add `correct_covariance`, `reweight_covariance`, `raw_location_()`,
`raw_covariance_()`, `raw_support_()`, `support_()` and `dist_()`.

## Usage

```mojo
from moxie.covariance import LedoitWolf, MinCovDet, EllipticEnvelope, GraphicalLasso

var lw = LedoitWolf()                       # LedoitWolf[DType.float64]
_ = lw.fit(X)                               # X: NDArray (n_samples, n_features)
var s = lw.shrinkage_()                     # Float64 in [0, 1]
var d2 = lw.mahalanobis(X_test)             # squared distances, (n,)

var mcd = MinCovDet(random_state=7, support_fraction=0.8)
_ = mcd.set_params(support_fraction=None)   # explicit None restores automatic support
_ = mcd.fit(X)
var inliers = mcd.support_()                # NDArray[DType.bool]

var detector = EllipticEnvelope(contamination=0.1, random_state=0)
var labels = detector.fit_predict(X)        # NDArray[DType.int64], +1 / -1

var gl = GraphicalLasso(alpha=0.05, mode="lars")
_ = gl.fit(X)
var P = gl.precision_().value()
```

Model files use the shared experimental API (see
[serialization](serialization.md)):

```mojo
from moxie.covariance import LedoitWolf, LedoitWolfSchema
from moxie.serialization import load_model, save_model

var model = LedoitWolf[DType.float32]()
_ = model.fit(X)
save_model[LedoitWolfSchema[DType.float32]](model, "covariance.moxie")
var restored = load_model[LedoitWolfSchema[DType.float32]]("covariance.moxie")
```

Schemas restore fitted or unfitted state without refitting, including robust
raw estimates and support masks, the EllipticEnvelope offset, graphical cost
histories and CV results. Caller-owned `RandomState` streams are not stored.

## Differences from scikit-learn

- `fit` and `set_params` mutate in place and return a mutable borrow; write
  `_ = model.fit(X)` when discarding it. Learned attributes are accessor
  methods. `get_params()` returns a typed record (`LedoitWolfParams`, ...);
  `set_params` accepts that record or keyword partial updates, and explicit
  `None` resets nullable options (`support_fraction`, `random_state`,
  `covariance`, `cv`, `n_jobs`). `clone` from `moxie.base` copies configuration
  only. See [interfaces](interfaces.md).
- Array results keep the static estimator dtype. Where NumPy promotes Float32
  to Float64 (centered empirical path, robust estimates), the port computes
  in Float64 and rounds stored arrays to Float32.
- `get_precision()` recomputes the pseudoinverse whenever no precision is
  stored, even after switching `store_precision` on post-fit (sklearn returns
  `None`).
- `random_state=None` uses an entropy-seeded native state, not NumPy's global
  RNG. A caller-owned `RandomState` can be passed via
  `fit(X, random_state)` / `fast_mcd(X, support_fraction, random_state)`.
- `fast_mcd(..., cov_computation_method=f)` takes a native function or closure
  `def(NDArray[DType.float64]) raises -> NDArray[DType.float64]` on uncentered
  Float64 support rows. As in sklearn, the one-feature path bypasses it.
- `EllipticEnvelope.score(X, y, sample_weight=None)` takes Int64 labels (vector
  or single-column matrix) and optional Float64 weights.
- `GraphicalLassoCV`: `alphas` is an `AlphaGrid` built from an Int count or a
  `List[Float64]` (explicit lists skip refinement). `cv` is `Optional[Int]`;
  for custom splitters materialize `List[IndexSplit]` and call
  `fit(X, splits=splits)`. `cv_results_()` is a typed record
  (`alphas`, `mean_test_score`, `std_test_score`, and a
  `(n_candidates, n_splits)` `split_test_score` matrix) with an appended
  alpha-zero reporting baseline. `n_jobs` uses native MAX CPU workers (negative
  counts back from logical cores, `0` raises); fold order and warm starts are
  preserved, and results match serial fits.
- `graphical_lasso` always returns costs and the iteration count instead of a
  flag-dependent tuple.
- Warnings are `Category: message` lines on stderr; errors are Mojo `Error`s
  with `ValueError:`, `NotFittedError:`, `LinAlgError:`, `FloatingPointError:`
  etc. prefixes. Graphical `verbose` iterations print to stdout.
- Composition: `cross_val_score(LedoitWolf(), X)` scores log-likelihood;
  `GridSearchCV` works through `DenseUnsupervisedSearchAdapter` with
  `search.fit(X, None)`. `make_pipeline(StandardScaler(), EllipticEnvelope())`
  forwards prediction, decision and sample scores, but labeled accuracy must be
  called on the final estimator directly.
- Not provided: feature names, metadata routing (`get_metadata_routing`,
  `fit(**params)`), Python warning objects, pickle, sparse input.

## Known gaps and numerical limits

- `error_norm` requires exactly the fitted covariance shape (no broadcasting);
  `log_likelihood` is rank-2 only.
- FastMCD exact ties resolve toward the lower index; NumPy's unstable sorts can
  pick a different support.
- Determinants use symmetric LDLᵀ (pivoted QR for nonsymmetric precision); for
  singular or ill-conditioned matrices, inverse rounding, determinant sign and
  finite-versus-`-inf` likelihoods can differ from sklearn's LU. This also
  affects the singular alpha-zero baseline row in `GraphicalLassoCV`.
- Alpha-zero graphical inversion uses Cholesky, then LDLᵀ; singular input
  raises `LinAlgError` (no pseudoinverse fallback).
- Graphical lasso computes in Float64 for Float32 input, so some Float32 cases
  that fail in sklearn's Cython CD kernel succeed here. Automatic Float32 alpha
  grids can differ in the last digits.
- Float32 shrinkage follows reference intermediates, including overflow to a
  NaN coefficient; low-bit matrix-product rounding can differ from BLAS.
- Empty alpha lists and automatic grids on zero off-diagonal covariance raise;
  an explicit one-point grid works (sklearn fails there).
- Invalid inputs or parameters leave fitted state intact. Numerical failures
  during refit can leave new location / shrinkage / raw robust state / CV
  results next to the previous covariance, following sklearn's assignment
  order; refit before use.

## Internal structure

Code lives in `src/moxie/covariance/`: `_empirical_covariance.mojo` (shared
`CovarianceModel`, `pinvh`, `fast_logdet`, Mahalanobis helpers),
`_shrunk_covariance_{fixed,adaptive}.mojo`, `_robust_covariance.mojo`,
`_elliptic_envelope.mojo`, `_graph_lasso_solver.mojo` (CD and LARS via
`_enet_gram.mojo` / `_lars_gram.mojo`), `_graph_lasso_cv.mojo` (uses
`moxie.model_selection` KFold and `cross_val_score`) and `_serialization.mojo`.

## Notebooks

- [plot_covariance_estimation.ipynb](../notebooks/covariance/plot_covariance_estimation.ipynb)
- [plot_mahalanobis_distances.ipynb](../notebooks/covariance/plot_mahalanobis_distances.ipynb)
- [plot_sparse_cov.ipynb](../notebooks/covariance/plot_sparse_cov.ipynb)
