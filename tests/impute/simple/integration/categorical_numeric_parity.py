"""UNIMPLEMENTED parity test: typed numeric categorical `SimpleImputer` and its `ColumnTransformer` composition.

Intent: Moxie `CategoricalNumericImputer` (typed numeric/bool categorical columns in a `ColumnTable`) must match
scikit-learn `SimpleImputer` on object-dtype arrays/frames for strategies most_frequent and constant: `statistics_`
(NaN reported as "missing"), `get_feature_names_out`, fitted and transformed values, pandas-output table columns,
the "Skipping features without any observed values" `UserWarning` text (positional and named), keep_empty_features,
and a `ColumnTransformer(make_pipeline(SimpleImputer(most_frequent), OrdinalEncoder()))` composition.

Scenarios:
- native domains Int64 (lo=2**53, hi=2**53+1, extra/fill=2**53+2: adjacent large integers must not collapse
  through Float64), Float32 and Float64 (lo=-1.5, hi=0.5, extra=9.25); object train 4x3 [count, empty (all
  missing), complete], query 2x3 with an unseen value and an all-missing row; strategy x keep_empty_features
  (False/True); positional and pandas-named variants; dropped-feature warning appears twice when keep=False.
- Bool domain: [[False,nan],[True,nan],[nan,nan]], fill_value=True, keep_empty_features=True (retained empty
  column is False).
- raw vs tagged columns: frames ["raw", "tagged"] for Int64 (2**53 pair, raw has no missing), Float32/Float64
  (raw has NaN), Bool (False/True); both strategies with fill_value=lo, pandas output fit and transform.
- composition: frame count=object[2**53+1, nan, 2**53], query [nan, 2**53+1]; ColumnTransformer([("category",
  make_pipeline(SimpleImputer(most_frequent), OrdinalEncoder()), ["count"])]) fit_transform, transform, names.
- native-only extra: non-finite constant fill_value raises "must be finite".

Tolerances:
- exact (Python scalar comparison to avoid NumPy coercing adjacent large integers).

Native side: tests/impute/simple/integration/categorical_numeric.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/impute/simple/integration/categorical_numeric_parity.py`.
"""
