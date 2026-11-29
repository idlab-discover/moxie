# LassoCV and ElasticNetCV

Import `LassoCV`, `ElasticNetCV`, `CoordinateCVParams`, and `LinearCV` from
`moxie.linear_model`. Both estimators fit dense Float32 and Float64 data with
a vector or single-column target. Their `.path` methods forward to the
[coordinate path API](../../elastic_net/docs/api.md#regularization-paths).

```mojo
var ratios: List[Float64] = [0.25, 0.5, 0.9]
var model = ElasticNetCV[](l1_ratio=ratios^, alphas=50, cv=3)
_ = model.fit(X, y, sample_weight=weights)
var predicted = model.predict(X)
```

`alphas` takes a count (default 100) or a typed `List[Float64]`. The count
generates a grid on the full training data for each `l1_ratio` using `eps`
(default `1e-3`). Explicit grids share one descending alpha sequence across
ratios and retain duplicates. ElasticNetCV takes a Float64 ratio (default 0.5)
or a typed list, in the order supplied. Automatic grids require positive
ratios. LassoCV fixes the ratio at 1, including its `.path`, and the shared
native parameter and learned-state records expose that value.

`cv` defaults to five unshuffled K-folds. Pass a fold count, a `LinearCV`
built from a KFold or explicit index list, or materialize a compatible splitter
with `LinearCV.from_cursor`. Each fold centers its training data when
`fit_intercept=True` and computes a warm-started path. Array sample weights
must be finite and nonnegative with positive mass in each train and test
fold. A scalar sample weight cancels. The estimator averages the possibly
weighted test MSEs equally across folds, chooses the first minimum in
ratio and alpha order, and refits on all samples.

`precompute=None` means auto. It uses Gram for tall training folds and
the residual solver for the full refit. Use `precompute=True` to compute
Gram in both steps, or `False` to use the residual solver. An optional
`gram` supplies a matrix subject to the existing prepared-design validation
and centering fallback. `max_iter=1000`, `tol=1e-4`, `positive=False`,
`selection="cyclic"` and `random_state=None` match the base fit defaults.
Seeded random selection and cyclic selection can parallelize folds with
`n_jobs`. Unseeded random selection uses serial folds to preserve access to
the shared RNG lease. Positive `verbose` reports fold batches and the refit
to standard error. Inputs are preserved for either value of `copy_X`.

`get_params` returns the typed configuration. Keyword and record
`set_params` calls return a mutable borrow for chaining. To clear an optional
value, set it to `None` on the record and pass the record back. Clone copies
configuration only. Fit replaces learned state on success and preserves it on
failure.

`alpha_` and `l1_ratio_` are Float64. `alphas_` is a Float64 array with
shape `(n_alphas,)`, or `(n_ratios, n_alphas)` for automatic grids with
multiple ratios. `mse_path_` is Float64 and uses the pinned reference's
`(n_ratios, n_alphas, n_folds)` order with singleton axes squeezed, including
rank zero when all sizes are one. `coef_` is a feature vector and
`intercept_` is a length-one array, both in the input dtype. `dual_gap_`
is a same-dtype scalar and `n_iter_` is an integer. Native `converged_`
reports whether the final refit met the dual-gap criterion. `predict` returns
a same-dtype vector and `score` computes R².

The CV composition uses native NuMojo rank-two multiplication for held-out
predictions. Numax's BLAS interface takes its own tensor storage, so using it
here would require copying the held-out design and each warm-started path.
Held-out prediction storage is bounded to one `(n_test, n_alphas)` matrix
per active fold. The reducers use Float64 accumulators and reuse family
preprocessing, row selection, and correlation operations. The pinned
differential tests allow low-bit differences from BLAS reduction order,
weighted normalization and Float32 rounding. Relative tolerances are
`3e-4` for Float32 and `2e-8` for Float64, with absolute tolerances scaled
to the target's magnitude or squared magnitude for loss quantities. One wide
weighted Float32 Lasso fixture uses a separate `0.11` absolute bound on its
MSE table. The standalone Gram path reproduces its larger coefficient
difference on identical prepared inputs. The residual path agrees within
`2.6e-6` in coefficients, and the CV check still requires the same selected
alpha and usual refit tolerances. Only the validation tooling uses Python
and scikit-learn.

## MultiTaskLassoCV and MultiTaskElasticNetCV

Import both from `moxie.linear_model`. They share the grid, fold, weight,
configuration and clone APIs above. Fit takes a matrix `y` with shape
`(n_samples, n_tasks)`, including one-column matrices. The automatic grid
uses the largest Euclidean norm of the weighted, optionally centered
feature-to-target correlations. Each fold averages the weighted test MSE
across tasks before the equal average across folds. The full-data refit
uses the dense multi-task block solver. Gram and positive fitting raise
`ValueError` when requested through the shared `CoordinateCVParams` surface.

`coef_` is `(n_tasks, n_features)`, `intercept_` is `(n_tasks,)`, and
`predict` returns `(n_samples, n_tasks)`, all in the feature dtype.
With `fit_intercept=False`, the native intercept array has one zero per
task. The pinned reference uses a scalar zero. `dual_gap_` is Float64,
matching the native multi-task refit.
`MultiTaskLassoCV` exposes the fixed `l1_ratio_` of 1 in the shared learned
state. `score` averages task R² uniformly. The `.path` methods accept the
same matrix paths as the [base multi-task estimators](../../multitask/docs/api.md).

Held-out predictions reuse NuMojo rank-two multiplication on a view of
one task's path coefficients at a time. This bounds each active fold's
prediction storage to `(n_test, n_alphas)`. Fold MSE uses Float64
accumulation. The pinned comparison uses the same numeric tolerances as
the single-target estimators, with the standard tolerance on every
multi-task fixture. The Cython validation copy initializes a sparse-only
workspace argument that the dense branch leaves unused.

Run the focused contracts and pinned-reference comparison from the repository
root with the locked toolchain.

```sh
python families/linear_model/tools/check.py coordinate_cv-test
python families/linear_model/tools/check.py coordinate_cv-parity-only
```
