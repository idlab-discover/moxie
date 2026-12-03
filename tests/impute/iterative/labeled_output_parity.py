"""UNIMPLEMENTED parity test: `IterativeImputer` labeled (pandas) and dense output configuration vs scikit-learn.

Intent: Moxie `IterativeImputer` with `set_output(transform="pandas"|"default")` must match scikit-learn's
`IterativeImputer` set_output behaviour: output shape, storage dtype, column names (including
`missingindicator_*` columns and `get_feature_names_out()` for dense output), values, runtime switching between
pandas and default output, and dtype handling of mixed-dtype and integer inputs. 33 comparisons in total.

Scenarios:
- settings random_state=17, max_iter=2, sample_posterior=True, add_indicator=True, BayesianRidge; Float32 and
  Float64.
- X 5x3 [age, empty (all NaN), count] with indices [19,2,36,11,5]; query 2x3 with index [41,12]: pandas fit,
  named and unnamed query transform; fresh model fit on array then named query; max_iter=0 on an all-NaN 2x1;
  default-output model fitted on a frame -> named transform; fit then transform (replay).
- max_iter=0, add_indicator=True on 3x2 [age, count]: dense fit_transform, `set_output()` with no args returns
  self and keeps pandas, pandas transform, pandas fit on frame, switch back to default.
- mixed-dtype frame: int64 age, float64 all-NaN "empty", count (case dtype), bool flag; query with float32
  "empty"; Float32 case casts the whole frame.
- integer input: int32 X with missing_values=0, uint16 reversed-view query -> Float64 output; then fitted on
  named frame and transform named query.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- indicator columns, names, shape and storage dtype exact; values Float32 atol=rtol=3e-4, Float64 5e-8.

Native side: tests/impute/iterative/integration/labeled_output.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/impute/iterative/labeled_output_parity.py`.
"""
