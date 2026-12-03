"""UNIMPLEMENTED parity test: ColumnTransformer inside FeatureUnion inside Pipeline vs scikit-learn.

Intent: compare a Moxie `Pipeline([FeatureUnion([ColumnTransformer passthrough, ...]), LinearRegression])`
with the same sklearn composition (`sklearn.pipeline.Pipeline`, `FeatureUnion`,
`sklearn.compose.ColumnTransformer`, `sklearn.linear_model.LinearRegression`). Checks transformed output,
predictions, score, `n_features_in_`, feature-name composition, and clone/refit behaviour.

Scenarios:
- dtypes Float64 and Float32; `i=arange(12)`, `X=[i, i%3, i%2]`, `y = 3 + 2i - 4(i%3) + 5(i%2)`
- `left = ColumnTransformer([("selected", "passthrough", [2, 0])])`,
  `right = ColumnTransformer([("selected", "passthrough", [1])])`,
  `FeatureUnion([("left", left), ("right", right)], transformer_weights={"right": 0.5})`
- `get_feature_names_out()` == `["left__selected__x2", "left__selected__x0", "right__selected__x1"]`;
  with `["a","b","c"]` -> `left__selected__c`, `left__selected__a`, `right__selected__b`;
  explicit empty input names raise `ValueError`
- nested: `ColumnTransformer([("nested", clone(left), [0,1,2])])` first name `nested__selected__x2`
- compared values: union transform, predict, score, n_features_in_ (3), `clone(pipe).fit(X, y+7)` predict,
  original predict unchanged after clone, in-place refit on `y+7`

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- transformed output and n_features_in_: exact
- Float64: rtol=atol=1e-10; Float32: rtol=atol=2e-5 (predictions, score, clone/refit)

Native side: tests/pipeline/test_compose_integration.mojo (sections `0` = Float64, `1` = Float32)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/compose_parity.py`.
"""
