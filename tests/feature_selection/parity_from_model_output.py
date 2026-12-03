"""UNIMPLEMENTED parity test: SelectFromModel output containers (set_output) and feature-name handling.

Intent: Moxie `SelectFromModel(LinearRegressionImportance(LinearRegression[dt]()), threshold=ModelThreshold(1))`
`transform_output`/`fit_transform_output` vs `sklearn.feature_selection.SelectFromModel(LinearRegression(),
threshold=1.0)` with `set_output(transform="pandas")` (Moxie "table" -> `ColumnTable`). Checks container kind
(matrix vs table), output column names, row counts, column count and values, for Float32 and Float64.

Scenarios:
- X = all (a, b, c, a*b) for a,b,c in {-1,1} (8x4), y = 2a - 4c, columns ["a","b","c","d"]; selects a, c.
- default output on ndarray -> matrix; table output on ndarray -> generated names ["x0","x2"]; fit on named
  table -> ["a","c"]; `feature_names_in_` == ["a","b","c","d"]; `fit_transform_table`.
- reordered column names at transform -> "feature names" error; NotFittedError before fit;
  `set_output(transform="pandas")` rejected natively ("output must be"); `set_output()` resets.
- clone is unfitted and refits to the same output; weighted refit (sample_weight = 1..8) then transform;
  bad weight shape raises and leaves state usable.
- `set_params(threshold=100)` -> empty (n, 0) output (sklearn "No features were selected" warning ignored);
  back to default output + threshold 1.
- `prefit=True` on fitted estimator_ with table output -> ["x0","x2"].
- `make_pipeline(MinMaxScaler, SelectFromModel(threshold=2))` with table output: names ["x0","x2"], transform
  replays fit_transform exactly.

Tolerances: - exact (values asserted bit-equal; output dtype must equal input dtype).

Native side: generated drivers only (builds/from-model-output-parity/{float32,float64}.mojo, -O1
--fp-mode=contract=off).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_from_model_output.py`.
"""
