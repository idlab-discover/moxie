"""UNIMPLEMENTED parity test: named-column selection semantics of `ColumnTransformer` vs scikit-learn.

Intent: Moxie `ColumnTransformer([("selected", "passthrough", key)], remainder="passthrough")` on named inputs
must match `sklearn.compose.ColumnTransformer` for every column-key form: fit_transform output, transform of a
reordered table with an extra column (selection by name), and `get_feature_names_out()`. Pandas is only an
oracle input adapter; no native Python binding.

Scenarios:
- dtypes Float32 and Float64; X = 3x3 frame [age, income, unused] with X[i,j] = j + 10*i;
  Z = 2x4 frame [unused, age, income, extra] (reordered + extra column).
- keys: ["income","age"]; slice("age","income"); make_column_selector(dtype_include=["floating"]);
  make_column_selector(dtype_include=["float32"]) (dtype-dependent selection); slice(2,None,-1); [1,0];
  boolean mask [False,True,False]. Case id `{index}_{bits}`.

Tolerances:
- exact (pure selection/concatenation, no arithmetic).

Native side: tests/compose/columns/named_parity_driver.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/columns/named_parity.py`.
"""
