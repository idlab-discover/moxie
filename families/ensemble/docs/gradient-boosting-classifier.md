# Dense gradient boosting classification

`GradientBoostingClassifier` fits stage-wise CART models with binary and
multinomial log loss or binary exponential loss. It accepts dense Float64
features by default and converts them once to the Float32 representation used
by the tree builder. Choose a feature or numeric label dtype at compile time.
Use `string_labels=True` with `moxie._labels.StringTarget` for strings.

```mojo
from moxie.ensemble import GradientBoostingClassifier

var model = GradientBoostingClassifier[DType.float32, DType.int64](
    n_estimators=40, max_depth=2, subsample=0.85, random_state=7,
)
_ = model.fit(X, y, sample_weight=weights)
var probabilities = model.predict_proba(X)
var leaves = model.apply(X)
```

`classes_` sorts labels and determines probability column order. Binary
`decision_function` returns a Float64 vector, and multiclass returns a
Float64 matrix with one column per class. Leaf IDs follow the reference
Float64 shape `(rows, stages, trees_per_stage)`. Each stage has one tree
for binary classification or one tree per class for multiclass classification.

- Fluent `fit` and `set_params` follow the estimator traits. Use
  `get_params()` and `set_params(params)` for typed configuration updates.
  `clone` copies configuration into an unfitted estimator.
- `init_()` exposes the fitted initial raw margins as an owned Float64
  vector. The default uses class priors, and `init="zero"` starts with
  zero margins. `estimators_()` returns independent tree copies in a nested
  stage-major list. `feature_importances_()` returns owned importances.
- Staged predictions, probabilities and margins return owned lists in stage
  order. Unfitted staged calls raise `NotFittedError`, including
  `staged_predict`, which can raise an attribute error in the reference.
  `predict_log_proba` returns natural log probabilities.
- The [random stream API](gradient-boosting-regressor.md#random-streams)
  supports integer seeds, the shared default stream and caller-owned streams.
  A warm start requires the same ordered
  classes and feature count and a nondecreasing stage count. Validation uses
  a stratified holdout when `n_iter_no_change` is set. Failed fits preserve
  the previous fitted state.
- Train loss is available as `train_score_`. With subsampling, the model
  records `oob_scores_`, `oob_improvement_` and the optional
  `oob_score_`. OOB vectors are initially empty. The deprecated
  `criterion` argument and single-column targets report through
  `fit_warnings`.

Use the [fit monitor API](gradient-boosting-regressor.md#fit-monitors) to
inspect a completed stage and stop training from a typed callback.

Use [named feature tables](gradient-boosting-regressor.md#named-feature-tables)
for ordered feature names in classification and regression. Part 2 still
tracks custom initial estimators and the gallery notebook.

## Scoped validation

Use the locked Mojo environment and run
`python families/ensemble/tools/check.py gb-classifier`. It compiles the
classifier with native contract and parity drivers, then uses the locally
built scikit-learn reference at `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
The drivers compare labels, class order, stage counts and monitor masks
exactly. Margins, probabilities and scores use an absolute and relative
tolerance of `1e-12`
to account for Float64 transcendental and reduction rounding. Leaf IDs and
feature importances use exact and `1e-12` comparisons, respectively, except
for two seed-29 multiclass fixtures where CART chooses opposite sides of a
tied partition on different features. Each fixture checks the affected
features' combined gain and exact leaf IDs on the other trees. Both fixtures
retain the same tolerance for every staged margin and probability.

Newton leaf updates group weights by leaf ID in input row order, matching
the reference's weighted bincount. The implementation uses the family
log-loss helpers and Numax Float64 `exp` and `log`. Binary derivative
exponentials use LLVM's scalar `llvm.exp`, which lowers to the platform
math library used by the reference. Numax `exp` differed at the last bit
on two binary fixtures and changed the chosen CART splits.
