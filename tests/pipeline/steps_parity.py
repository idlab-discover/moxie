"""UNIMPLEMENTED parity test: sequential step access, naming and slicing of pipelines.

Intent: compare Moxie `make_pipeline` / `Pipeline` step indexing, `named_steps`, generated step names, renaming
through `set_params(steps=...)`, slice lengths and fitted outputs with sklearn `make_pipeline`,
`Pipeline.__getitem__`, `StandardScaler` and `DummyRegressor`.

Scenarios:
- X = `[[0.0],[2.0]]`, y = `[0.0, 8.0]`; `pipe = make_pipeline(StandardScaler(), DummyRegressor())`
- identity: `pipe[0] is pipe[-2]`, `pipe[1] is pipe[-1] is named_steps["dummyregressor"]`
- clone + `set_params(steps=[("standardscaler", ...), ("regression", ...)])` -> renamed step names; then
  replacing the last step under a duplicate name `"standardscaler"` -> `named_steps` collapses duplicates
- duplicate auto-names: `make_pipeline(StandardScaler(), StandardScaler())` -> `standardscaler-1`,
  `standardscaler-2`
- supervised: len, first transformed value, prediction; nested `make_pipeline(StandardScaler(), pipe)`
  lengths; slices `pipe[:-1]`, `pipe[-1:99]`, `pipe[-99:99]`, `pipe[2:0]` (empty slice reports fitted):
  lengths, prefix transform, tail/full predict, `prefix.get_feature_names_out()`
- transformers: two-scaler chain values and `scalers[:].transform`; live slice `scalers[:1]` after refit on
  `[[4.0],[6.0]]`
- `named_steps` order plus fitted flag (`check_is_fitted` on the regressor)

Tolerances:
- exact (numbers and names)

Native side: tests/pipeline/test_pipeline_steps.mojo (lines supervised, nested, slices, transformers,
refit_slice, slice_feature, named_steps, renamed_steps, duplicate_steps)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/steps_parity.py`.
"""
