"""UNIMPLEMENTED parity test: `Pipeline.set_output` propagation through `IterativeImputer` and `SimpleImputer`.

Intent: Moxie `Pipeline.set_output(transform="pandas")` must propagate to an `IterativeImputer` step and later
steps as scikit-learn's `Pipeline`/`_safe_set_output` does: pandas tables with Float64 columns and generated
names, `set_output(transform=None)` leaving the configuration unchanged, `"default"` returning ndarrays, and
predictions through a terminal `DummyRegressor`.

Scenarios:
- X = [[2,1],[4,nan],[6,5]], y = [1,2,3].
- clone(make_pipeline(IterativeImputer(max_iter=0), SimpleImputer()).set_output("pandas")): fit_transform table,
  step-0 transform table, set_output(transform=None).transform still a table; set_output("default") -> step and
  pipeline transform return ndarrays.
- make_pipeline(IterativeImputer(max_iter=0), SimpleImputer(), DummyRegressor()).set_output("pandas").fit:
  step 0 and step 1 tables, predict.

Tolerances:
- exact (names, shapes, Float64 values and predictions).

Native side: tests/impute/iterative/integration/pipeline_output.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/impute/iterative/pipeline_output_parity.py`.
"""
