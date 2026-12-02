# Dense GradientBoostingRegressor

```mojo
from moxie.ensemble import GradientBoostingRegressor

var model = GradientBoostingRegressor(
    loss="quantile", alpha=0.9, n_estimators=50,
    subsample=0.8, random_state=42,
)
_ = model.fit(X, y)
var predictions = model.predict(X)
var stages = model.staged_predict(X)
```

Use Float64 feature matrices by default or instantiate
`GradientBoostingRegressor[DType.float32]`. Both paths use Float32 features
in the regression trees. The target is a Float64 vector or single-column
matrix, and optional sample weights are a Float64 vector. Training and
prediction require finite features. As in scikit-learn, `apply` also
accepts NaNs and returns a Float64 matrix of leaf IDs in sample and stage
order.

The regressor supports squared error, absolute error, Huber and quantile
losses. It starts from a fitted loss-dependent constant, `init="zero"`, or
predictions from a custom regressor. It builds a native squared-error
decision tree on each negative gradient, reusing the prepared Float32
feature matrix. For the three nonsquared losses it replaces the terminal
values with the loss-specific residual updates. An integer `random_state`
reproduces row subsampling, tree splitter seeds and holdout selection. `n_iter_no_change` enables holdout
early stopping. Warm starts retain the fitted initializer, trees, and
boosting RNG. To extend a fit, use `set_params(n_estimators=...)` or update
the typed `GradientBoostingRegressorParams` record. `clone` keeps only
configuration. A fitted copy and the trees returned by `estimators_()`
own their state.

`init_()` returns the fitted constant as a Float64 scalar. `estimators_()`
returns an owned list in stage order, with one tree per stage.
`staged_predict` returns a list of independent Float64 prediction vectors.
`feature_importances_()` returns normalized impurity importances and is also
available through `FeatureImportancesProvider`. `train_score_`,
`oob_scores_` and `oob_improvement_` are Float64 vectors. Fits without
subsampling history have empty OOB vectors and `oob_score_ = None`.
`score` computes R² and accepts optional evaluation weights.

An explicit `criterion` alias and a column-shaped target record the
reference warnings in `fit_warnings`. `verbose` reports the stage and training loss in native
text. The constructor supports the built-in initializer, `"zero"`, and
[custom initial estimators](#custom-initial-estimators). Sparse inputs follow
the existing ensemble sparsity deferral. If a pathological weighted fit
produces a nonfinite stage gradient, fit raises a Mojo error and preserves
the previous model.

## Random streams

Both boosters accept an integer seed at construction. The validation split
starts at that seed on every fit. Boosting stages start at the seed on fresh
fits and retain their own stream position on warm starts. With
`random_state=None`, holdout and stage draws use the process-wide stream.
Use `seed_global_random_state` from `moxie.utils._random` to reproduce that stream.

To share a caller-owned stream, pass it to the array or table `fit` overload.
This keyword overrides any constructor seed for the call and combines with
`sample_weight` and `monitor`.

```mojo
from moxie.utils._random import RandomState
from moxie.ensemble import GradientBoostingRegressor

var rng = RandomState(42)
var model = GradientBoostingRegressor(warm_start=True, n_estimators=10, subsample=0.8)
_ = model.fit(X, y, random_state=rng)
_ = model.set_params(n_estimators=20)
_ = model.fit(X, y, random_state=rng)
```

Mojo scopes the mutable borrow to each fit. Pass the same stream again to
continue its sequence, including any draws made between fits. Switching between
borrowed and constructor-configured streams requires a fresh fit. Estimator
copies and clones carry no reference to a caller-owned stream. Failed fits
preserve fitted model state. Draws already made from caller-owned or global
streams remain consumed. Stage fitting holds an exclusive lease on the
shared default stream. A monitor that needs randomness can use its own
stream.

## Custom initial estimators

```mojo
from moxie.ensemble import GradientBoostingRegressor
from moxie.tree import DecisionTreeRegressor

var model = GradientBoostingRegressor(
    init=DecisionTreeRegressor(max_depth=1, random_state=17),
    n_estimators=50, random_state=42,
)
_ = model.fit(X, y, sample_weight=weights)
var fitted_init = model.initial_estimator_()
```

Pass a `DecisionTreeRegressor[DType.float32]` directly as `init`. To use a
different copyable native estimator implementing `SupervisedEstimator` and
`Predictor`, specify `GradientBoostingRegressor[feature_dtype, Initializer]`.
Its input must be a
dense Float32 or Float64 array. It receives a Float64 target vector and
returns a Float64 vector or single-column matrix with one finite prediction
per row. Like scikit-learn, boosting rounds features to Float32 before the
initializer sees them. Mojo then widens the rounded matrix for a Float64
initializer. Explicit sample weights require the initializer's weighted-fit
trait with a dense Float64 or Float32 vector.

The booster clones the supplied configuration and fits its own initializer
on the training rows. With early stopping, those rows exclude the validation
split. Warm starts reuse the fitted initializer. Access an owned copy through
`initial_estimator_()`. The existing `init_()` scalar accessor is for the
built-in constant modes. A custom initializer manages its own random state,
and the regressor releases the process-wide stream between holdout selection
and stage fitting so the initializer can use that stream during fit.

## Named feature tables

Both boosters accept a [`ColumnTable`](../../../docs/compose/named-columns.md)
with the estimator's feature dtype in `fit`, `predict`, `score`, `apply`, and
staged prediction. The classifier also accepts it for decision values and
probabilities, including staged calls. The table fit accepts the same
sample weights and monitor as the array fit.

```mojo
from moxie.compose import ColumnTable

var table = ColumnTable(X, ["temperature", "humidity"])
_ = model.fit(table, y)
var predictions = model.predict(table)
```

Learned `feature_names_in_` is an owned `Optional[List[String]]` in table
column order. Every successful fit records its input names, including a warm
start. Array fits and unfitted clones have `None`. Failed fits preserve the
previous names and fitted model. Table prediction and scoring after a named
fit require the fitted names in the same order. Positional arrays and
tables passed to `apply` use column order, as do tables passed to a model
fitted on an array. These positional calls add no feature-name warnings.

Compose borrows the underlying numeric block for ordinary tables and gathers
individually added numeric and Boolean columns in schema order. Encode stored
categorical or text columns before passing them to either booster.

## Fit monitors

Both dense gradient boosting estimators accept a typed closure through
`fit(X, y, monitor=callback)`. Use `sample_weight=weights` to pass a borrowed
weight vector in the same call.

```mojo
from moxie.ensemble import GradientBoostingStage
from numojo import NDArray

def stop_after_ten(
    stage: GradientBoostingStage, raw: NDArray[DType.float64], in_bag: List[Bool],
) -> Bool:
    return stage.iteration == 9

_ = model.fit(X, y, monitor=stop_after_ten)
```

The callback runs after the entire stage and its losses are computed, before
holdout early stopping. Returning `True` keeps the current stage and ends
the fit. The zero-based iteration continues from the fitted stage count on
warm starts. The callback belongs to this fit call. If it raises, the
estimator keeps its previous fitted state, including any owned seeded
stream snapshot.

The public `GradientBoostingMonitor` function type describes the callback
signature. The callback receives a typed stage record and borrows the
training buffers for the duration of the call. It can capture additional data
and copy any buffers it needs to retain. `GradientBoostingStage` exposes
`iteration`, `train_score`, `oob_score`, and `oob_improvement`. The two OOB
fields are optional and describe the current stage when subsampling is
active. `raw` contains the current predictions for regression and raw
margins for classification. Regression uses a vector. Classification uses
a matrix with one column for binary classification or one per class for
multiclass classification. `in_bag` gives the subsampling mask in the same
training row order. With a holdout, the buffers reflect the selected
training split and its order.

## Scoped validation

The [diabetes gallery notebook](../../../notebooks/ensemble/plot_gradient_boosting_regression.ipynb)
compares test predictions, the 500-stage MSE curves, and both impurity and
held-out permutation importances against the pinned reference.

Run `python families/ensemble/tools/check.py gb-regressor` from the root
with the locked toolchain on `PATH` and its `share/max` as `MODULAR_HOME`.
The check compiles the public estimator and the directly affected pipeline
composition, then compares stage counts, leaf IDs, staged predictions,
training and OOB histories, R², importances and monitor traces to the pinned
reference. Custom-initializer cases use a decision stump with all four
losses and exercise unweighted, weighted, warm-start, and holdout fits.
Floating values use absolute and relative tolerance of `1e-12` for
reduction-order rounding. Stage counts and leaf IDs must match exactly.

Run the dedicated named-input check against pandas and the pinned reference.
Use the comparison dependencies from
[the histogram booster named-input setup](hgb-categorical.md).

```sh
PYTHONPATH="$PWD/families/ensemble/builds/hgb-named-oracle" PYTHONDONTWRITEBYTECODE=1 \
  python families/ensemble/tools/check.py gb-named
```

It checks exact feature names, stage counts, labels and leaf IDs. Scores,
margins, probabilities and staged regression predictions use the same
`1e-12` tolerances for Float64 rounding.
