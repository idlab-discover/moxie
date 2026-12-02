# Linear models (`moxie.linear_model`, mirrors `sklearn.linear_model`)

30 of the 44 public names in `sklearn.linear_model` are implemented in pure
Mojo:

- least squares, Ridge (all dense solvers), and RidgeCV/RidgeClassifierCV;
- coordinate-descent ElasticNet/Lasso, their multi-task variants, CV
  estimators and paths;
- LARS/LassoLars, with CV and information-criterion selection;
- orthogonal matching pursuit;
- BayesianRidge;
- LogisticRegression and LogisticRegressionCV with eight solvers.

The SGD family, GLMs, robust regressors and ARDRegression are not
implemented. Inputs are dense NuMojo `NDArray[dtype]` with a compile-time
`dtype` of Float32 or Float64. Every estimator defaults to Float64. `X` is
`(samples, features)` and targets are `(samples,)` or `(samples, outputs)`.
Strided views are accepted, and caller arrays are never mutated, even with
`copy_X=False`. Classifier labels are Boolean or integer-valued numeric arrays
(`label_dtype`, default Int64).

## Public API

| Name | Status | Key notes |
| --- | --- | --- |
| `LinearRegression` | implemented | SVD least squares (`tol` is the singular-value cutoff) or NNLS (`positive=True`). Supports weights and vector/matrix targets. `rank_`/`singular_` are `None` for NNLS. |
| `Ridge` | implemented | Solvers `auto`, `svd`, `cholesky`, `lsqr`, `sparse_cg`, `sag`, `saga`, and `lbfgs` (positive). `alpha` is a scalar or one value per target. |
| `RidgeClassifier` | partial | Numeric/Boolean labels, 0/1 multilabel indicators and `ClassWeight`. No string labels. |
| `ridge_regression` | partial | Returns `RidgeRegressionResult` (`coef`, optional `n_iter`, optional `intercept`). `return_intercept=True` uses SAG. Weights must be a vector, not a scalar. |
| `RidgeCV` | partial | Efficient LOO (`gcv_mode` eigen/svd, `alpha_per_target`, `store_cv_results`) or explicit folds via `GridSearchCV`. Named or `RidgeCVScorer` scoring. No splitter/scorer metadata forwarding. |
| `RidgeClassifierCV` | partial | LOO or stratified/explicit folds, class and sample weights, named or `RidgeClassifierCVScorer` scoring. Same label and metadata limits as above. |
| `ElasticNet`, `Lasso` | implemented | Cyclic/random selection, residual or Gram solver (`precompute`, or `fit(X, y, gram=G)`), warm start, positivity, independent multi-output fits, static `path`. |
| `ElasticNetCV`, `LassoCV` | implemented | Single target. `alphas` is a count or `List[Float64]`, `l1_ratio` a value or list. Weighted fold MSE, refit, parallel folds. |
| `MultiTaskElasticNet`, `MultiTaskLasso` | implemented | Block coordinate descent with group penalty, cyclic or random, warm start, weights. Targets must be matrices. |
| `MultiTaskElasticNetCV`, `MultiTaskLassoCV` | implemented | Matrix targets with task-averaged weighted MSE. Gram and positive raise. |
| `enet_path`, `lasso_path` | implemented | Vector (residual or Gram) and matrix (block) paths. Return `CoordinatePathResult`. Weights are normalized and applied natively. |
| `Lars`, `LassoLars` | implemented | Full path or endpoint (`fit_path`), optional Gram/Xy, jitter, positivity (LassoLars), per-target paths. Fit is unweighted. |
| `LarsCV`, `LassoLarsCV` | implemented | Single target. Fold paths with interpolated MSE and refit. Unweighted fit. |
| `LassoLarsIC` | implemented | AIC/BIC with supplied or estimated noise variance (OLS or NNLS). Single target. |
| `lars_path`, `lars_path_gram` | implemented | Vector target, `method="lar"`/`"lasso"`. Return `LeastAnglePathResult` with diagnostics in `warnings`. |
| `OrthogonalMatchingPursuit` | implemented | Count or tolerance, direct or Gram, multi-output, per-target `n_iter_`/`premature_`. |
| `OrthogonalMatchingPursuitCV` | implemented | Single target, at least two features. Folds come from `OMPCV`. |
| `orthogonal_mp`, `orthogonal_mp_gram` | implemented | Return `OMPGramResult` (`coef`, `n_iters`, `premature`, optional per-target `paths`). |
| `BayesianRidge` | implemented | Single target, weights, posterior `sigma_`, evidence `scores_`. `predict(X, return_std=...)` or `predict_std(X)`. |
| `LogisticRegression` | partial | `lbfgs`, `newton-cg`, `newton-cholesky`, `newton-cd` (binary), `newton-cd-gram`, `sag`, `saga`, `liblinear` (binary). Penalty set via `l1_ratio`/`C`. Fit/score weight requests. No string labels. |
| `LogisticRegressionCV` | partial | All eight solvers, `Cs` count or list, `l1_ratios` grid, refit or fold averaging, about 58 named scorers or a typed `LogisticRegressionCVScorer`, and `legacy_attributes()`. No scorer/splitter metadata routing. |
| `ARDRegression` | not implemented | |
| `HuberRegressor` | not implemented | |
| `QuantileRegressor` | not implemented | Needs a native LP solver. |
| `RANSACRegressor` | not implemented | |
| `TheilSenRegressor` | not implemented | |
| `PoissonRegressor` | not implemented | |
| `GammaRegressor` | not implemented | |
| `TweedieRegressor` | not implemented | |
| `SGDClassifier` | not implemented | |
| `SGDRegressor` | not implemented | |
| `SGDOneClassSVM` | not implemented | |
| `Perceptron` | not implemented | |
| `PassiveAggressiveClassifier` | not implemented | |
| `PassiveAggressiveRegressor` | not implemented | |

Native names exported alongside the sklearn API:

- Parameter records: `LinearRegressionParams`, `RidgeParams`,
  `RidgeClassifierParams`, `RidgeCVParams`, `RidgeClassifierCVParams`,
  `ElasticNetParams`, `LassoParams`, `CoordinateCVParams`,
  `MultiTaskElasticNetParams`, `MultiTaskLassoParams`, `LeastAngleParams`,
  `LeastAngleCVParams`, `LassoLarsICParams`,
  `OrthogonalMatchingPursuitParams`, `OrthogonalMatchingPursuitCVParams`,
  `BayesianRidgeParams`, `LogisticRegressionParams`,
  `LogisticRegressionCVParams`.
- Configuration and results: `ClassWeight`, `LinearCV`, `OMPCV`,
  `CoordinatePathResult`, `LeastAnglePathResult`, `OMPGramResult`,
  `RidgeRegressionResult`, `LogisticRegressionCVLegacyAttributes`.
- Custom-scorer traits: `RidgeCVScorer`, `RidgeClassifierCVScorer`,
  `LogisticRegressionCVScorer`.
- Capability traits: `LinearRegressor`, `LinearClassifier`,
  `ProbabilisticLinearClassifier`, `OnlineLinearRegressor`,
  `OnlineLinearClassifier`. These are traits, not estimators.

## Usage

```mojo
from moxie.linear_model import LinearRegression, Ridge, RidgeClassifier, Lasso

var ols = LinearRegression()
ols.fit(X, y)                                  # y (n,) or (n, k)
var ridge = Ridge(alpha=0.1)
ridge.fit(X, y, sample_weight=2.0)             # scalar or (n,) weights
var clf = RidgeClassifier()                    # Float64 features, Int64 labels
clf.fit(X, labels)
var lasso = Lasso(alpha=0.1)
_ = lasso.set_params(selection=String("random"), random_state=0).fit(X, y)
print(ols.score(X, y), clf.score(X, labels))
```

```mojo
from moxie.linear_model import ClassWeight, LogisticRegression, LogisticRegressionCV

var model = LogisticRegression(C=0.5, class_weight=ClassWeight.balanced_weights())
var proba = model.fit(X, y).predict_proba(X)

var cv_model = LogisticRegressionCV(
    Cs=[0.01, 0.1, 1.0, 10.0], l1_ratios=[0.0, 0.5, 1.0],
    solver="newton-cd-gram", cv=5, scoring="neg_log_loss",
)
_ = cv_model.fit(X, y)
```

## Differences from scikit-learn

- **Typed parameters.** Each estimator has a `...Params` record from
  `get_params()`. `set_params` accepts the record or keyword updates. Use the
  record to reset an `Optional` field to `None`. `fit` and `set_params` mutate
  in place and return a mutable borrow, so calls can be chained. `clone`
  copies configuration only. A failed fit keeps the previous fitted state.
- **`intercept_` is always an array**, one entry per output, including a
  length-1 array for a single target and zeros when `fit_intercept=False`.
  sklearn uses a scalar in those cases.
- **Shape rules.** `LinearRegression` keeps the target's rank: a one-column
  target gives `(1, p)` coefficients. Ridge and RidgeCV ravel single-column
  targets as the pinned sklearn does. Binary `LogisticRegression.coef_` is
  `(1, p)`. Binary RidgeClassifier `coef_` is `(p,)`. OMP keeps the feature
  axis for single-feature fits.
- **Diagnostics instead of warnings.**
  - Coordinate estimators: `converged_` (`List[Bool]`), with `n_iter_` as
    `List[Int]` and `dual_gap_` as an array per output.
  - OMP: `premature_` per target.
  - LARS: `fit_warnings` (`List[FitWarning]`).
  - Logistic: `n_iter_` (an Int32 array).

  There are no Python `ConvergenceWarning`s and no verbose logging.
- **CV configuration.** `cv` is a `LinearCV` (`OMPCV` for OMP CV). It is
  implicitly constructible from an `Int`, a `KFold` or `List[IndexSplit]`.
  `LinearCV.from_cursor(splitter.split(...))` materializes any native splitter.
  Grids are typed: `alphas` / `Cs` as a count or `List[Float64]`.
- **Gram matrices.** For coordinate estimators, pass Gram matrices as a
  separate argument (`fit(X, y, gram=G)`, `gram=` on LARS/CV constructors),
  not through `precompute`. `precompute=None` means sklearn's `"auto"`.
- **Path functions** return typed records instead of tuples. Iteration counts
  are always included (`return_n_iter` only fills
  `CoordinatePathResult.n_iters`). Per-target LARS attributes (`alphas_`,
  `active_`, `coef_path_`, `n_iter_`) are lists even for one output.
- **Random state** is `Optional[Int]`. `None` draws from Moxie's process-wide
  stream. Mutable RandomState objects are not accepted.
- **Weights.** Scalar weights expand to a vector, except in coordinate
  estimators, where they cancel. Coordinate fits reject negative weights and
  normalize weights to sum to `n_samples`. SAG/SAGA and the Newton logistic
  solvers accept signed weights.
- **Labels.** `RidgeClassifier[dtype, label_dtype]` and
  `LogisticRegression[dtype, label_dtype]` take label arrays. Use
  `DType.bool` for Boolean targets. Explicit `ClassWeight` keys are `Int`
  (0/1 for Boolean).
- **BayesianRidge.** `predict(X, return_std=True)` returns a Variant holding
  `(mean, std)`. `predict_std(X)` returns the tuple directly.
- **LogisticRegressionCV.** Fields use the modern
  (`use_legacy_attributes=False`) layout. Call `legacy_attributes()` for the
  legacy dictionary snapshot. The ratio axis uses `[0.0]`/`[1.0]` where
  sklearn uses `[None]`.
- **Precision.** Solvers accumulate in Float64 and store results in the
  feature dtype. This includes Float32 NNLS and LIBLINEAR results, which
  sklearn returns as Float64.
- **Metadata routing.** `LogisticRegression` has
  `set_fit_request`/`set_score_request` and routes weights through native
  pipelines with a `metadata` dictionary. Other estimators accept only direct
  `sample_weight=`.

## Known gaps and numerical limits

- The 14 unimplemented estimators in the table: SGD family, Perceptron,
  passive-aggressive, GLMs, robust regressors, ARDRegression.
- No sparse input, no `sparse_coef_`, `sparsify`/`densify`, feature names
  (`feature_names_in_`) or string class labels.
- No linear model implements `ModelSchema` persistence (see
  [serialization](serialization.md)).
- Multi-task CV estimators reject Gram and `positive`. Multi-task paths
  require an explicit grid for `l1_ratio=0`.
- ElasticNet/Lasso with an intercept that materially recenters the design
  silently discards a supplied Gram, as sklearn does.
- Logistic Newton-Cholesky and Newton-CD-Gram fall back to L-BFGS on
  singular/ill-conditioned Hessians. The pivot test differs from SciPy's
  condition estimate, so borderline systems can switch at a different
  iteration. Newton-CG uses a strong-Wolfe bisection line search, so step
  lengths and iteration counts can differ. SAG/SAGA apply updates eagerly in
  Float64, so stopping epochs can differ slightly from sklearn's lazy
  updates.
- Unpenalized multinomial fits can differ from sklearn by a common
  per-class offset in coefficients and decisions. Probabilities are the
  same.
- LARS, OMP and LassoLarsIC knots, active-set order and iteration counts can
  change near ties or rank thresholds. CV alpha/candidate selection can flip
  when scores differ only by roundoff.
- `LinearRegression` uses a scalar one-sided Jacobi SVD and is markedly
  slower than LAPACK `gelsd` on large tall matrices.

## Internal structure

Implementations are in `src/moxie/linear_model/`:

- `_linear_base.mojo` holds the shared centering, intercept, decision, R² and
  Gram helpers.
- `_cd_fast.mojo` is the residual and Gram coordinate engine.
- `_least_angle.mojo` holds the LARS paths and `_omp.mojo` the OMP solver.
- `_linear_loss.mojo` and `_logistic_solver.mojo` hold the logistic loss and
  Newton solvers.
- `_sag.mojo` implements SAG/SAGA, shared by Ridge and Logistic.
- `_linear_cv.mojo` defines `LinearCV`.

Dense factorizations come from `moxie._linalg` and NNLS/L-BFGS-B from
`moxie._optimize` (see [linalg](linalg.md), [optimize](optimize.md)).
LIBLINEAR comes from `moxie.svm._liblinear`. Per-algorithm tests live under
`families/linear_model/algorithms/*/tests`. The
`families/linear_model/shared/{smooth_engine,sgd_engine}` directories contain
only prerequisite probes, not working engines.

## Notebooks

- [plot_ols_ridge.ipynb](../notebooks/linear_model/plot_ols_ridge.ipynb)
- [plot_lasso_and_elasticnet.ipynb](../notebooks/linear_model/plot_lasso_and_elasticnet.ipynb)
- [plot_bayesian_ridge_curvefit.ipynb](../notebooks/linear_model/plot_bayesian_ridge_curvefit.ipynb)
- [plot_logistic_multinomial.ipynb](../notebooks/linear_model/plot_logistic_multinomial.ipynb)
