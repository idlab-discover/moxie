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
losses. It starts from the fitted loss-dependent constant or `init="zero"`
and builds a native squared-error decision tree on each negative gradient,
reusing the prepared Float32 feature matrix. For the three nonsquared
losses it replaces the terminal values with the loss-specific residual
updates. An integer `random_state` reproduces row subsampling, tree
splitter seeds and holdout selection. `n_iter_no_change` enables holdout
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
text. The current constructor supports the built-in initializer and
`"zero"`. Custom initial estimators, fit monitors, named feature tables,
and a mutable object-style random state remain open. Sparse inputs follow
the existing ensemble sparsity deferral. If a pathological weighted fit
produces a nonfinite stage gradient, fit raises a Mojo error and preserves
the previous model.

Run `python families/ensemble/tools/check.py gb-regressor` from the root
with the locked toolchain on `PATH` and its `share/max` as `MODULAR_HOME`.
The check compiles the public estimator and the directly affected pipeline
composition, then compares stage counts, leaf IDs, staged predictions,
training and OOB histories, R² and importances to the pinned reference.
Floating values use absolute and relative tolerance of `1e-12` for
reduction-order rounding. Stage counts and leaf IDs must match exactly.
