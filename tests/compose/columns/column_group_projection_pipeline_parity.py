"""UNIMPLEMENTED parity test: transformer-only `Pipeline` training projections over grouped mixed tables.

Intent: Moxie `make_pipeline("passthrough", "passthrough", columns)` and a nested prefix pipeline must match
scikit-learn's `Pipeline.fit_transform`/`transform` under metadata routing: training projections use cross-fitted
`TargetEncoder` values (differ from transform(train)), `set_output(transform="pandas")` labels, clone, terminal
fit, and a downstream `StandardScaler` fitted on the leak-free projection rather than full-data encodings.

Scenarios:
- data as in `column_group_routing_parity.py`; columns = ("num", make_pipeline(SimpleImputer(median),
  StandardScaler())), ("onehot", OneHotEncoder dense ignore), ("target", TargetEncoder(continuous,
  GroupKFold(3), smooth=1.0)); pipe = make_pipeline("passthrough", "passthrough", columns).
- dense fit_transform(train, y, groups); transform(test); transform(train); TypeError on unknown kwarg;
  ValueError on short groups; pandas-labeled fit_transform; clone fit_transform; clone fit -> transform(test).
- prefix: clone(pipe).set_output("default") nested in make_pipeline(prefix, StandardScaler()); fit/transform,
  fit_transform, last column must differ from StandardScaler on prefix.transform(train); only the final step
  set to pandas -> column names x0..xN.
- native labels: labeled, inference, training_inference, after_invalid, default, configured, dense, clone,
  terminal_fit, prefix_dense, prefix_inference, prefix_labeled, prefix_default, prefix_configured,
  prefix_after_invalid, prefix_fit, prefix_fit_after_invalid; names == labeled columns == get_feature_names_out;
  spans == output_indices_.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- one-hot span exact for non-prefix outputs; *_after_invalid exactly equal to native counterparts;
  all outputs atol=rtol=1e-12 (numeric scaling and smoothed category means).

Native side: tests/compose/columns/column_group_projection_pipeline.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/columns/column_group_projection_pipeline_parity.py`.
"""
