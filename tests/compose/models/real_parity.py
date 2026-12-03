"""UNIMPLEMENTED parity test: `ColumnTransformer` over real Moxie imputers/scalers vs scikit-learn.

Intent: Moxie `ColumnTransformer` and `make_column_transformer` composed with real `SimpleImputer(median)`,
`StandardScaler` and `MinMaxScaler` (as remainder) must match scikit-learn for named (DataFrame) and positional
(array) column keys: fit_transform, transform of held-out rows, imputer `statistics_`, refit, feature names
(`num__age`, `remainder__pclass`, `x0`-style positional names, `verbose_feature_names_out=False`, auto names
`simpleimputer__x0`, `standardscaler__x2`) and `output_indices_`.

Scenarios:
- Float64 and Float32; columns [age, fare, sibsp, pclass]; data(rows, offset): k = arange(rows)+offset,
  age = 20 + (7k % 31), fare = (13k % 17)*3.25 + 0.5, sibsp = k%4, pclass = 1 + k%3; NaN in age where k%5==1 and
  in fare where k%7==3; X = data(12, 0), Z = data(5, 12).
- named: ColumnTransformer([("num", SimpleImputer(median), ["age","fare"]), ("cnt", StandardScaler(),
  ["sibsp"])], remainder=MinMaxScaler()) -> fit_transform, transform, statistics, refit on Z then transform X.
- positional: same with [0,1], [2], remainder="passthrough" -> positional, positional_transform.
- short names: verbose_feature_names_out=False on the frame -> original names.
- auto: make_column_transformer((SimpleImputer(median), [0,1]), (StandardScaler(), [2])).
- native ids "{is_float32}-named" and "{is_float32}-positional".

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float64 1e-12, Float32 2e-6 (Moxie Float64-accumulated moments vs NumPy reductions; a few Float32 ulps);
  imputation, selection and median statistics are exact.

Native side: tests/compose/models/real_components.mojo, tests/compose/models/real_components_float32.mojo,
tests/compose/models/real_positional.mojo (with tests/compose/support/real_components_case.mojo).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/models/real_parity.py`.
"""
