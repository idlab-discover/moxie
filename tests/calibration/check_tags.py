"""UNIMPLEMENTED parity test: calibration estimator tags vs sklearn `get_tags`.

Intent: Moxie's shared tag provider for calibration vs `sklearn.utils.get_tags(CalibratedClassifierCV(...))`,
before and after fit. Compared fields: `input_tags.one_d_array`, `input_tags.two_d_array`, `_skip_test`.

Scenarios:
- data: 12 rows, `y = rows % 2`, `X = (2*y + rows/10).reshape(-1, 1)`
- default: `CalibratedClassifierCV(cv=2)` (implicit base), numeric labels
- numeric: `CalibratedClassifierCV(GaussianNB(), cv=2, method="isotonic")`
- string: `CalibratedClassifierCV(GaussianNB(), cv=2, method="temperature")`, labels "ant"/"zèbre"
- each unfitted and fitted (6 lines `name fitted one_d two_d skip_test`)
- exact

Native side: tests/calibration/test_tags.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/calibration/check_tags.py`.
"""
