"""UNIMPLEMENTED parity test: VarianceThreshold output containers (set_output) and feature names.

Intent: Moxie `VarianceThreshold[dt]` with `set_output(transform="table")` (`ColumnTable`) vs
`sklearn.feature_selection.VarianceThreshold().set_output(transform="pandas")`: output column names, row counts
and values for Float32 and Float64; then `set_output(transform="default")` returns a plain ndarray of the input
dtype.

Scenarios:
- X = [[0,3,0,2],[0,1,0,7],[0,2,0,-4]] (constant columns a and c), columns ["a","b","c","d"].
- fit_transform on ndarray -> generated names (x1, x3); fit_transform on named table -> ["b","d"]; clone then
  fit_transform on table; set_params(threshold=100) -> empty (3, 0) table (sklearn "No features were selected"
  warning ignored); default output + threshold=0 -> ndarray.

Tolerances: - exact (output dtype must equal input dtype).

Native side: generated driver only (builds/variance-output-parity/check.mojo). Related checked-in native test:
tests/feature_selection/test_variance.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_variance_output.py`.
"""
