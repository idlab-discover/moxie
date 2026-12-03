"""UNIMPLEMENTED parity test: supervised pipeline whose final step only has `fit_transform` (no `transform`).

Intent: check that Moxie `Pipeline` with a training-only final estimator matches sklearn `Pipeline` dispatch:
the pipeline exposes `fit_transform` but not `transform`, `fit_transform` on the final step is preferred over
`fit`, and `predict`, refit, clone + `set_params` and nesting give the same scalar results.

Scenarios:
- probe `Shift(offset=2)`: `fit` no-op, `transform(X) = X + offset`
- probe `TrainingOnly`: `fit` must not be called; `fit_transform(X, y) = X + y + 100`; `predict(X) = X + 10`
- `Pipeline([("prefix", Shift()), ("final", TrainingOnly())])`: `fit_transform(5, 7)`, `predict(1)`,
  refit `fit_transform(8, 3)`
- `clone(pipe).set_params(prefix__offset=4)` nested as `Pipeline([("prefix", Shift(3)), ("final", fresh)])`:
  has `fit_transform`, no `transform`; `fit_transform(5, 7)`, `predict(1)`
- expected sequence (from these probes): `[114, 13, 113, 119, 18]`

Tolerances:
- exact

Native side: tests/pipeline/test_sequential.mojo (`check_training_only_final`, prints the `training_only` line)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/supervised_training_transform_parity.py`.
"""
