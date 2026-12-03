"""UNIMPLEMENTED parity test: `Pipeline(ColumnTransformer, DummyRegressor)` composition vs scikit-learn.

Intent: Moxie `Pipeline` with a `ColumnTransformer` step and `DummyRegressor` must match scikit-learn's
`Pipeline`, `ColumnTransformer` and `DummyRegressor`: transformed columns, mean/median predictions, `clone` plus
nested `set_params` (`dummy__strategy`, `columns__remainder`), refit, `n_features_in_` of the final step, and
feature names. Native policy: a failed column fit preserves learned state (sklearn does not promise rollback).

Scenarios:
- Float64 and Float32; vector and two-output (y, y+10) targets (native ids "{is_float32}-{multi}").
- X = arange(4)*10 + arange(3) (4x3), Z = 100 + arange(2)*10 + arange(3); y = arange(4)*2.
- pipe = Pipeline([("columns", ColumnTransformer([("selected", "passthrough", [2, 0, 2])],
  remainder="passthrough", n_jobs=2)), ("dummy", DummyRegressor())]); names
  [selected__x2, selected__x0, selected__x2, remainder__x1]; dummy n_features_in_ == 4.
- clone + dummy__strategy="median" fit with y[0] = 100; original pipe still predicts the old mean; refit;
  after_failure (== refit); columns__remainder="drop" -> 3 features after refit.
- outputs: transformed, mean, median, original, refit, after_failure, drop_remainder, updated.

Tolerances:
- exact (small integer selections, means and medians are representable in both dtypes).

Native side: tests/compose/pipeline/main.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/pipeline/parity.py`.
"""
