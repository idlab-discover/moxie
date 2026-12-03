"""UNIMPLEMENTED parity test: positional `ColumnTransformer` scenarios and error contract vs scikit-learn.

Intent: Moxie `ColumnTransformer`/`make_column_transformer` built with native test doubles must match
`sklearn.compose.ColumnTransformer` per scenario and dtype: fit_transform output, transform of unseen rows,
output dtype, `get_feature_names_out()`, `output_indices_`, `transformers_` records (name, fitted kind
estimator/unfitted/passthrough/drop, resolved columns), and for invalid configurations the exception type and
message (prefix match). Doubles: Scale(f) <-> FunctionTransformer(X*f, feature_names_out="one-to-one");
Center <-> StandardScaler(with_std=False); Expand <-> FunctionTransformer interleaving [x, x**2] with names
f, f^2; Short <-> FunctionTransformer(X[:-1]). make_column_transformer names compared after renaming
functiontransformer->scale, standardscaler->center.

Scenarios (each in Float64 and Float32; X=6x5, Z=3x5 from default_rng(20261001) normal*3+1):
- lists; passthrough_weights (transformer_weights {a:0.5, remainder:10}); remainder_estimator (drop + Center
  remainder); forms (negative/duplicate indices, reverse slice(4,0,-2), boolean mask); callable column selector
  (last two) + remainder; empty selections ([], all-False mask) with drop and Expand; masks; names_false
  (verbose_feature_names_out=False); names_format ("{feature_name}@{transformer_name}"); make
  (make_column_transformer); dense_center.
- errors: err_duplicate (duplicate names), err_reserved ("remainder" name), err_dunder ("a__b"), err_mode
  ("dorp"), err_remainder (remainder="keep"; compare only the InvalidParameterError prefix because the set order
  is hash-dependent), err_threshold (sparse_threshold=1.5), err_range (column 5), err_mask (short mask),
  err_full_slice (stepped slice), err_string (string key on array), err_scalar_center / err_scalar_passthrough
  (scalar int key), err_rows (transformer drops a row), err_collision (duplicate output names with
  verbose_feature_names_out=False), err_features (transform with 3 columns).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float64 atol=rtol=1e-12; Float32 1e-6 (composition is exact; tolerance covers Center's Float64-accumulated mean
  vs NumPy pairwise mean). Names, spans, records and error messages exact.

Native side: tests/compose/columns/parity_driver.mojo (reads a fixture file of cases).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/columns/parity.py`.
"""
