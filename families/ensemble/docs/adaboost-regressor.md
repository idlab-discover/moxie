# Dense AdaBoostRegressor

`AdaBoostRegressor(random_state=17)` fits depth-three decision trees with
AdaBoost.R2. `loss` accepts `"linear"` (the default), `"square"` and
`"exponential"`. Training draws a weighted bootstrap for each weak regressor.
Prediction takes the first value at or above half the cumulative estimator
weight after sorting the member predictions for each row.

Use Float64 features by default or select `feature_dtype=DType.float32` at
compile time. Targets are Float64 vectors or single-column arrays. Prediction
returns a Float64 vector. A custom native regressor needs matching feature,
target and prediction types and ordinary supervised fit. Decision and extra
tree seeds are assigned per stage before the bootstrap draw. A custom
`SeededEstimator` receives the same stream. Integer seeds replay on each fit,
omission uses the process stream, and `fit_with_random_state` advances a borrowed
stream. Named `ColumnTable` inputs record and validate feature names and their
order. A matrix refit clears the names.

The typed parameter record keeps configuration separate from fitted state.
`clone` returns an unfitted estimator. Inspect fitted members by indexing or
iterating over `estimators_`. Staged prediction and R² methods return owned
lists. The estimator error and weight vectors have length `n_estimators`
even when fit stops early. As in scikit-learn, a first learner with error at
least 0.5 is kept as the single predictor with zero weight, yielding NaN
weighted feature importances. Learners with Float64 feature importances expose
the same weighted aggregation through `feature_importances_()`. A fit error
preserves the last successful fit.

The implementation uses the shared weighted `RandomState.choice`, dense
`select_rows`, NumPy-order weight sum and Float64 power. Weighted median
prediction sorts value/weight pairs in one reused row buffer using the Mojo
standard library. Numax and NuMojo `argsort` return indices and would require
a separate values array and weight gather for each row. Numax Float64
`exp` and `log` evaluate the exponential loss and stage confidence.

Run `python families/ensemble/tools/check.py adaboost-regressor` with the
locked toolchain. The comparison uses the pinned scikit-learn source and
checks fitted stages and member seeds exactly. Float64 comparisons use
absolute and relative tolerances of `1e-12` for reduction and transcendental
rounding. Fixtures include the regression gallery's noisy sinusoid with
the same already-advanced RNG.

The [regression gallery](../../../notebooks/ensemble/plot_adaboost_regression.ipynb)
plots the depth-four tree and boosted curves side by side. It also compares the
staged R² scores and checks the next draw from the borrowed stream.
