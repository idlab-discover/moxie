"""UNIMPLEMENTED parity test: mixed text, categorical and numeric table through `ColumnTransformer`.

Intent: Moxie `ColumnTransformer` with dtype selectors plus a `CountVectorizer` text column must match
`sklearn.compose.ColumnTransformer` + `make_column_selector` + `CountVectorizer(dtype=float64)`: values, feature
names and output spans, with the text column selected by name and by position.

Scenarios:
- train: color=Categorical[red,blue,red,amber,blue], review=string["Cafe tea tea" (with e-acute), "",
  "green tea", "cafe noir", "GREEN cafe"], age=[10,nan,30,40,20]; query (reordered + extra "unused" string
  column): age=[35,nan,15], review=["Tea CAFE", "unknown", "green green"], color=[green,None,red].
  Non-ASCII tokens and case folding matter.
- model: ("num", make_pipeline(SimpleImputer(median), StandardScaler()), selector(dtype_include="number")),
  ("cat", OneHotEncoder(dense, ignore), selector(dtype_include="category")),
  ("words", CountVectorizer(dtype=np.float64), key) with key="review" (case mixed_text_name) and key=1
  (case mixed_text_position).
- selector checks: dtype_include="string" -> [review]; dtype_exclude="string" -> [color, age].
- native labels per case: fit, transform, after_failed_refit, after_fit (== transform).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- numeric block (column 0) atol=rtol=1e-12 (Float64 reduction order); one-hot and count blocks, names and spans
  exact.

Native side: tests/compose/columns/mixed_text.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/columns/mixed_text_parity.py`.
"""
