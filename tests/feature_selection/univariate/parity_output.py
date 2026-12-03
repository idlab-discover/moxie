"""UNIMPLEMENTED parity test: univariate selector output containers (set_output) and feature names.

Intent: Moxie `SelectKBest`, `SelectPercentile`, `SelectFpr`, `SelectFdr`, `SelectFwe`, `GenericUnivariateSelect`
with `BuiltinScorer[dt]("chi2")` and `transform_output` / `set_output(transform="table")` (`ColumnTable`) vs the
sklearn selectors with `chi2` and `set_output(transform="pandas")`. Checks container kind, output column names,
row counts, shape and values, Float32 and Float64.

Scenarios:
- y = repeat([0,1], 16); X columns ["signal"=y, "noise"=tile([0,1],16), "reverse"=1-y, "constant"=1].
- Selectors: SelectKBest(k=2), SelectPercentile(percentile=50), SelectFpr/SelectFdr/SelectFwe(alpha=0.05),
  GenericUnivariateSelect(mode="k_best", param=0) (empty selection; sklearn warning ignored).
- Per selector: NotFittedError on transform; default fit_transform -> matrix; table output on ndarray ->
  generated names; fit on named table; `feature_names_in_`; reordered names -> "feature names" error;
  `set_output(transform="pandas")` rejected natively ("output must be"); `set_output()` keeps table; clone is
  unfitted and refits identically; back to default -> matrix and reordered names still rejected;
  `fit_transform_table` names match the named fit.
- `make_pipeline(MinMaxScaler, SelectKBest(chi2, k=2))` with table output: fit_transform and transform replay.

Tolerances: - exact (values asserted bit-equal; output dtype must equal input dtype).

Native side: generated drivers only (builds/univariate-output-parity/{float32,float64}.mojo, -O1
--fp-mode=contract=off). Related checked-in native tests: tests/feature_selection/univariate/test_selectors.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/univariate/parity_output.py`.
"""
