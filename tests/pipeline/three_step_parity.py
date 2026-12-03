"""UNIMPLEMENTED parity test: three-step pipelines, slices, and principal-component-regression CV/grid search.

Intent: compare Moxie three-argument `make_pipeline` compositions (`StandardScaler -> PCA -> LinearRegression`
"PCR" and a `StandardScaler -> StandardScaler -> PCA` reducer) with sklearn. Checks step names, feature names,
`n_features_in_`, predictions, slices, inverse transforms, PCA `score`, clone + `set_params` refit,
`cross_val_score`, and `GridSearchCV` over `pca__n_components`.

Scenarios:
- dtypes Float32 and Float64; `rng = RandomState(2718)`, `samples = rng.normal(size=(30,5)) * [1,2,3,4,5]`,
  `targets = samples @ [0.4,-0.2,0.5,0.1,-0.3]`; train = first 24 rows, query = last 6; the Python side wrote
  these arrays to a fixture `.txt` next to the driver binary and passed it as an argument
- PCR `make_pipeline(StandardScaler(), PCA(n_components=2, svd_solver="full"), LinearRegression())`:
  `named_steps`, `n_features_in_`, `reference[:-1].get_feature_names_out()`, predict (dtype preserved),
  `clone(...).set_params(pca__n_components=1)` predict, `score(X, y)`, slices `[:-1]` transform,
  `[1:]` predict on `[:1]` output, `[-1:]` predict on `[:-1]` output, `[:]` predict
- duplicate names: `make_pipeline(StandardScaler(), StandardScaler(), LinearRegression())`
- `cross_val_score(pcr, X, y, error_score="raise")` (5-fold); `GridSearchCV(pcr, {"pca__n_components":
  [3, 1, 2]}, error_score="raise")`: candidate order, `rank_test_score`, `best_index_`, best rank, per-split
  scores, mean scores, refit predict and score
- reducer `make_pipeline(StandardScaler(with_std=False), StandardScaler(with_mean=False), PCA(2, "full"))`:
  names, `get_feature_names_out()`, `n_features_in_`, fit_transform, transform, inverse_transform,
  `score(query)`, clone with n_components=1, slices `[1:2]`, `[:-1]`, `[:]`

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- names, widths, candidate order, ranks, best index: exact
- numeric: Float32 rtol=atol=3e-4, Float64 rtol=atol=2e-8 (PCA and least squares use different
  factorization kernels)

Native side: tests/pipeline/three_step_parity_driver.mojo (reads the fixture via Mojo `parity_io`
`Fixture`/`fixture_lines`; emits result sections per dtype and `names`/`duplicates`/`reducer_names`/
`reducer_features`/`prefix_features` lines)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/three_step_parity.py`.
"""
