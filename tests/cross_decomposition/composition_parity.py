"""UNIMPLEMENTED parity test: PLS grid search, labeled projections and routed PLS pipelines vs scikit-learn.

Intent: Moxie cross-decomposition estimators composed with `GridSearchCV`, `Pipeline`, `StandardScaler`,
`ColumnTransformer` and pandas output must match scikit-learn's `sklearn.cross_decomposition` (`PLSRegression`,
`PLSCanonical`, `CCA`, `PLSSVD`) in the same compositions: per-fold search scores and candidate order, best index
and score, refit predictions, labeled projection column names (`plsregression0`, ...), and metadata-routed
`copy` requests through nested pipelines (query arrays must never be mutated).

Scenarios:
- fixture(dtype, outputs): 53 rows x 4 deterministic columns (sin latent + sin/cos noise + 5*col offset); targets
  are linear combinations plus cos noise; outputs=0 -> 1-D y, outputs=2 -> two columns.
- search: GridSearchCV(PLSRegression(), {"n_components": [3, 1, 2]}, default 5-fold cv) on (Float64, 1-D y) and
  (Float32, 2 targets); fold records ordered (candidate, fold); winner index/score; predict(x).
- labeled projections: make_pipeline(StandardScaler(), est(n_components=2).set_output(transform="pandas")) for
  PLSRegression, PLSCanonical(algorithm="svd"), CCA, PLSSVD; fit_transform X-scores == transform(x); native keys
  `{Name}`, `{Name}Direct`, `{Name}Configured`; "Forwarded": PLSRegression(2) pandas scores into
  make_column_transformer((StandardScaler(), ["plsregression1"])) (select a labeled score by name).
- routed projections (enable_metadata_routing): Float32 and Float64, make_pipeline(scaler, make_pipeline(scaler,
  PLSRegression(2).set_transform_request(copy="pls_copy"))) with pls_copy False/True (RoutedPLS_{dtype}_{copy});
  pandas variant with inner scaler copy="inner_copy" (RoutedPLSOutput/Labeled_{dtype}); single-level pandas
  pipeline (RoutedPLSTable).
- mutable prefix: prefix PLSRegression(2) returning only X scores with copy="prefix_copy", final
  PLSRegression(1) pandas with copy="final_copy", scaler copy="scaler_copy"; for copy False/True compare
  MutablePrefix{Table,Output}_{copy}, FirstPrefix{Table,Output}_{copy}, FirstPrefixInput_{copy}.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- fold scores and best score atol=1e-10, rtol=0 (both promote to Float64; reduction order/libm rounding);
  candidate order and best index exact; predictions and Float64 projections atol=rtol=1e-10; Float32 routed
  projections 2e-6.

Native side: tests/cross_decomposition/composition.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/cross_decomposition/composition_parity.py`.
"""
