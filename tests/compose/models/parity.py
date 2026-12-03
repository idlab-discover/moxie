"""UNIMPLEMENTED parity test: `ColumnTransformer` -> `TransformedTargetRegressor(LinearRegression)` consumer.

Intent: a real composed Moxie consumer (column transform with `FunctionTransformer(sqrt, inverse=square)` on one
column plus passthrough, then `TransformedTargetRegressor` with a `LinearRegression` regressor and sqrt/square
target transformer) must match scikit-learn's `ColumnTransformer`, `TransformedTargetRegressor`,
`FunctionTransformer` and `LinearRegression`: transformed features, weighted fit predictions, weighted R2 score,
state preserved after a failed fit, refit on scaled targets, and clone refit.

Scenarios:
- Float64 and Float32; n_jobs 1 and 2 (native ids "{is_float32}-{jobs}").
- i = arange(12): X = [(i+1)**2, 100+i, i%3]; y = (3 + 2(i+1) + i%3)**2 + i%2; sample_weight = i%4 (includes
  zero weights).
- ct = ColumnTransformer([("root", FunctionTransformer(np.sqrt, inverse_func=np.square, validate=True), [0]),
  ("raw", "passthrough", [2])]); model.fit(ct.fit_transform(X, y), y, sample_weight=w).
- outputs: transformed, prediction, after_failure (== prediction), score (weighted), refit (ct and model refit on
  4*y), clone_refit (== refit).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float64 1e-8; Float32 3e-4 (native widened Jacobi SVD vs LAPACK); Float32 R2 score 3e-3 (native scoring widens
  accumulation).

Native side: tests/compose/models/main.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/models/parity.py`.
"""
