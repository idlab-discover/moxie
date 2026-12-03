"""UNIMPLEMENTED parity test: `TransformedTargetRegressor` fit/predict/score/warnings/errors vs scikit-learn.

Intent: Moxie `TransformedTargetRegressor` (default `LinearRegression` regressor, func/inverse_func via
`FunctionTransformer`) must match `sklearn.compose.TransformedTargetRegressor` per case: regressor coef_ and
intercept_, predictions (shape and dtype included), R2 `score` (with and without sample/score weights),
`n_features_in_`, the exact ordered fit warning texts (check_inverse round-trip warnings from both
`FunctionTransformer` and the wrapper), and for error cases the exception type and message.

Scenarios (each Float64 and Float32; data from default_rng(20261001); X normal, y = X@coef + 0.5 + noise,
positive variants y = exp(...)):
- functions: identity (None), log (log/exp), sqrt (sqrt/square), shift (y+1 / identity, broken inverse), clip
  (min(y,5) / identity), forward_only (log, no inverse -> error).
- identity (30x4), identity-wide (5x8, n < p), identity-column (y shape (n,1)), identity-multi (2 targets), log,
  log-weighted (uniform weights with ~20% zeros), log-multi (3 targets), sqrt-column, shift, shift-unchecked
  (check_inverse=False), single-sample.
- clip-none / clip-transformer-only / clip-both: n=300, y clipped to [-4,4] with one row set to 9 at index 4, 3 or
  30, so the violation lies outside both inverse-check subsamples (FunctionTransformer checks y[::3], the wrapper
  y[::30]), only in the first, or in both -> exact warning set.
- errors: error-forward-only, error-nan, error-inf, error-empty (len-0 y), error-length (X/y mismatch; compare only
  the exception type since the message belongs to the regressor).
- score edge cases: score-signed-weights (negative and zero entries), score-zero-weights (all zero),
  score-cancelled-weights ([1,-1,0,...]), score-column-weights (shape (n,1)), score-single-zero-weight (one row);
  ValueError/ZeroDivisionError from scoring must match exactly.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- absolute on value/scale, relative tol*max(1,|y|max): Float64 1e-8 (LAPACK gelsd vs native one-sided Jacobi SVD);
  Float32 3e-4 (sklearn float32 LAPACK vs native Float64 accumulation); R2 3e-3 for Float32 (native score
  accumulates in Float64, r2_score in input dtype), 1e-8 for Float64.
- warnings exact, except log-32, log-weighted-32, log-multi-32: float32 log/exp round trip straddles
  FunctionTransformer rtol=1e-7 (depends on the math library's ulp accuracy, not the estimator); numerical results
  still compared there.

Native side: tests/compose/target/parity_driver.mojo (reads a fixture file of cases).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/target/parity.py`.
"""
