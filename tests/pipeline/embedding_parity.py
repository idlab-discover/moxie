"""UNIMPLEMENTED parity test: StandardScaler -> ClassicalMDS training-only embedding pipelines.

Intent: compare Moxie pipelines ending in `ClassicalMDS` with sklearn `make_pipeline(StandardScaler(),
sklearn.manifold.ClassicalMDS())`. Checks the capability surface (pipeline has `fit_transform`, has no
`transform` / `inverse_transform`), `fit_transform` output, `embedding_` after `fit`, `set_params` refit, and
nested pipelines with routed per-step `sample_weight` aliases.

Scenarios:
- dtypes Float32 and Float64; X = `[[0,3,1],[1,5,5],[2,4,2],[3,0,6],[5,1,4]]`
- fitted = `fit_transform(X)`; fit = `clone(pipe).fit(X)[-1].embedding_`;
  refit = `set_params(classicalmds__n_components=1).fit_transform(X, zeros(5))` (y ignored)
- nested = `make_pipeline(StandardScaler(), clone(fitted pipe))`, `fit_transform(X)`
- weighted_nested (routing on): outer scaler `set_fit_request(sample_weight="outer_weight")`, inner scaler
  `"inner_weight"`, weights `1..5`, both `fit_transform(X, zeros, ...)` and `clone(nested).fit(...)`
  then `[-1][-1].embedding_`

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32: rtol=atol=2e-6 (scaling and pairwise-distance rounding before the Float64 eigensolve)
- Float64: rtol=atol=2e-11 (eigensolver differences)

Native side: tests/pipeline/test_pipeline_embedding.mojo (sections `float32`, `float64`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/embedding_parity.py`.
"""
