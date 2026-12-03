"""UNIMPLEMENTED parity test: RFE, RFECV and SequentialFeatureSelector output containers and feature names.

Intent: Moxie `RFE`, `RFECV` and `SequentialFeatureSelector` over Lasso (`LassoImportance` for RFE/RFECV) with
`transform_output` / `fit_transform_output` / `set_output(transform="table")` (`ColumnTable`) vs the sklearn
selectors around `Lasso(alpha=0.125, fit_intercept=False)` with `set_output(transform="pandas")`. Checks container
kind, output column names, row counts, shape and values, Float32 and Float64.

Scenarios:
- X = 3 x {(a, b, c, a*b) for a,b,c in {-1,1}} (24x4), y = 4a + 2c, columns ["a","b","c","d"].
- Selectors: `RFE(n_features_to_select=2)`, `RFECV(cv=3, min_features_to_select=2)` (native `SequentialCV(3)`),
  `SequentialFeatureSelector(n_features_to_select=2, cv=3)`, and "empty": SFS with n_features_to_select=0.125
  (selects 0 features; sklearn "No features were selected" warning ignored).
- Sequence per selector: NotFittedError on transform; default fit_transform -> matrix; table output on ndarray ->
  generated names; fit on named table; `feature_names_in_`; reordered names -> "feature names" error;
  `set_output(transform="pandas")` rejected natively ("output must be"); `set_output()` keeps table; clone is
  unfitted and refits identically; back to default -> matrix; `get_feature_names_out` == fit_transform_table names
  == earlier named fit names; fit_transform column count.
- Except "empty": `make_pipeline(StandardScaler, selector)` with table output: fit_transform, transform replay,
  and (SFS) refit then transform.

Tolerances: - exact (values asserted bit-equal; output dtype must equal input dtype).

Native side: generated drivers only (builds/wrapper-output-parity/<kind>-<dtype>.mojo, -O1
--fp-mode=contract=off).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_wrapper_output.py`.
"""
