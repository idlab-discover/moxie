"""UNIMPLEMENTED parity test: calibration on named (DataFrame) features with native label types.

Intent: Moxie calibration on named dense tables vs sklearn `CalibratedClassifierCV(GaussianNB)` fit on a
pandas DataFrame. Checks `feature_names_in_`, `classes_` in native label dtype, weighted `score`, exact
predictions, `predict_proba` agreement, and that reordered feature-name columns are rejected (ValueError
mentioning "feature names").

Scenarios:
- data: 24 rows, `features = column_stack((2*(rows%2) + rows%7, rows%5))`, columns ["masse", "hauteur"],
  `weights = 1 + (rows*5)%11`, `training_weights = 1 + (rows*2)%7`
- string: Float32 table, labels "ant"/"éland", routing on, GaussianNB requests sample_weight="training_weight",
  cv=3 ensemble
- numeric: Float64 table, labels `2**53 + rows%2`, routing off, cv=3, `ensemble=False`, sample_weight

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- names, classes, predictions exact; weighted score atol=1e-14; probabilities rtol=5e-6, atol=5e-6

Native side: tests/calibration/test_typed_tables.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/calibration/check_typed_tables.py`.
"""
