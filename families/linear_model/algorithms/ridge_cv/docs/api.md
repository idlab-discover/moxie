# Dense RidgeCV

Import `RidgeCV` and `RidgeCVParams` from `moxie.linear_model`.
The estimator takes Float32 or Float64 `NDArray` features `(samples, features)`
and same-dtype targets `(samples,)` or `(samples, targets)`. Both array and
scalar sample weights are supported through keyword `sample_weight=`.
Features, targets and weights can be strided. The fit leaves all input
storage untouched.

```mojo
var candidates: List[Float64] = [0.01, 0.1, 1.0]
var ridge = RidgeCV[DType.float64](
    alphas=candidates^, alpha_per_target=True, store_cv_results=True,
)
var predictions = ridge.fit(X, y, sample_weight=weights).predict(X)
```

The default candidates are `[0.1, 1.0, 10.0]`. A single Float64 or a
`List[Float64]` is accepted. Candidate values must be positive and finite.
Leave-one-out selection (`cv=None`, `scoring=None`) maximizes negative mean squared
leave-one-out error in the weighted design. The first candidate wins exact
ties. Differences in reduction order can change the winner when candidates'
errors differ only by roundoff, as with some weighted constant targets.
`gcv_mode=None`, `"auto"` and `"eigen"` factor the sample Gram matrix when
samples are no more numerous than features and the feature covariance
otherwise. Explicit `"svd"` factors the design matrix. The intercept is
unpenalized and enabled by default. X and y are centered and rescaled in
Float64 in either input dtype. After selection, the shared Ridge SVD solver
fits the selected penalty on the full prepared data in Float64.

`alpha_` and `best_score_` are Float64 values held in the same typed union
used by Ridge for alpha configuration. With `alpha_per_target=True` and more
than one target they each hold a `List[Float64]` in target order. `coef_`,
`intercept_` and predictions have the feature dtype. One-target coefficients
and predictions are vectors, including for a column target. The intercept
is a vector, including a length-one vector for a single target and zeros
with `fit_intercept=False`. `n_features_in_` records the fitted column count.
Public `score()` computes uniform-average R², with optional sample weights.

`cv_results_` is an `Optional[NDArray[dtype]]` containing squared
leave-one-out residuals when `store_cv_results=True`. Its shape is
`(samples, alphas)` for a vector target and `(samples, targets, alphas)`
for a matrix target. Fit replaces the fitted model on success. An error
during fit leaves the previous fitted state available. The typed parameter
record supports keyword updates and can reset optional configuration to
`None`. Clone copies configuration into an unfitted estimator.

Explicit `cv` folds, alternative scorers and RidgeClassifierCV remain open
under tracking PR #8. Passing an explicit fold count or scorer raises.

## Validation

With the locked toolchain on PATH, run
`python families/linear_model/tools/check.py ridge_cv-test` followed by
`python families/linear_model/tools/check.py ridge_cv-parity-only`. Parity
loads the pinned scikit-learn `_base.py` and `_ridge.py` directly and
compares both dtypes, all GCV modes, wide and tall designs, rank deficiency,
weighted fits, per-target selection, and coefficient and diagnostic shapes.
The oracle also checks the analytic errors against independently refitted
leave-one-out Ridge models. Alpha selection is checked exactly. Numerical
tolerances account for spectral factorization and reduction order and for
Float32 public outputs.
