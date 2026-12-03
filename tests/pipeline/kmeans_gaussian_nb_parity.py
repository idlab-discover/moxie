"""UNIMPLEMENTED parity test: KMeans transformer feeding GaussianNB in a dense pipeline.

Intent: compare Moxie `make_pipeline(KMeans(10, ...), GaussianNB())` (KMeans used as a distance transformer)
with the same sklearn pipeline. Checks classes, predictions and non-degenerate `predict_proba`, for a fresh
fit and for a cloned pipeline refit with changed `var_smoothing` and shifted labels.

Scenarios:
- dtypes Float32 and Float64; `i=arange(20)`, `X=[4*(i%10) + i//10, (7i)%11]`, `y = 7 if i%10>=5 else -2`
  with `y[[2,17]] = [7,-2]` (label noise); query `i=arange(5)`: `[9i+2, (3i)%11]`, `query[2]=[18,10]`
- `KMeans(10, n_init=4, random_state=0)`; refit case: `clone(pipe).fit(...)`, then
  `set_params(gaussiannb__var_smoothing=0.05).fit(X, y+10)`
- guard: at least one probability strictly in (0.05, 0.95)

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes and predictions: exact
- probabilities: Float32 atol 4e-6, Float64 atol 1e-12

Native side: tests/pipeline/test_kmeans_gaussian_nb.mojo (sections `float32`, `float32_refit`, `float64`,
`float64_refit`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/kmeans_gaussian_nb_parity.py`.
"""
