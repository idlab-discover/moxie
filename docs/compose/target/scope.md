# Scope

Dense `NDArray[float32/float64]` targets of rank 1 or 2 (rank ≥ 3 reaches the
transformer, which for functions rejects it as sklearn does). Any regressor
satisfying `RegressorMixin` with `NDArray[dtype]` targets and predictions;
any `InverseTransformer & UnsupervisedEstimator` target transformer on
`NDArray[dtype]`.

Fit accepts [typed sample-weight requests](api.md#fit-sample-weight-requests).
Remaining gaps include sparse `X`, arbitrary fit and predict metadata,
and HTML display. Both implementations reject sparse `y`.

Dependencies: local compose helpers and the live LinearRegression dependency
from moxie-linear_model, declared with its numerical closure in Moxie’s
`DEPENDENCIES.json`. Run `pixi run test` and `pixi run parity` from Moxie.

Matrix regressors also accept native `ColumnTable` through fit/predict/score
overloads, with owned feature names and prediction name/order validation.
Regressors typed for `ColumnTable[dtype]` receive mixed tables directly. The
wrapper retains the fitted width and names, and the regressor validates
inference inputs.
Pandas/polars bindings are intentionally excluded.
