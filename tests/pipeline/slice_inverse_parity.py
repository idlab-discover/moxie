"""UNIMPLEMENTED parity test: `inverse_transform` through borrowed Pipeline slices.

Intent: compare Moxie pipeline slices (`pipe[:-1]`, `pipe[:]`, `pipe[1:]`, `pipe[1:2]`, nested-pipeline slices)
sharing fitted steps with the parent against sklearn `Pipeline` slicing with `StandardScaler` and `PCA`.
Checks inverse transforms and that slices see a refit of the parent.

Scenarios:
- dtypes Float32 and Float64; X = 9 rows `[[-6,-3],[-5,-2],[-4,-3],[-3,-2],[3,3],[4,2],[5,3],[6,2],[0,9]]`,
  query `[[-4,-2],[5,2],[0,18]]`
- `pipe = make_pipeline(StandardScaler(), PCA(n_components=1), StandardScaler(with_mean=False))`;
  prefix `pipe[:-1]` taken before fit; `prefix.inverse_transform(query)` with wrong width -> `ValueError`
- prefix, full, tail (`pipe[1:]`), leaf (`pipe[1:2]`) inverse transforms of the matching forward outputs
- `nested = Pipeline([("scaler", pipe[0]), ("tail", pipe[1:])])`: `nested[:]`, `nested[:-1]`, `nested[-1:]`
- after `pipe.fit(X + 2)`, the earlier prefix slice reflects the refit (`refitted_prefix`)

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32 atol 1e-5; Float64 atol 1e-12

Native side: tests/pipeline/test_pipeline_slice_inverse.mojo (sections `float32`, `float64`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/slice_inverse_parity.py`.
"""
