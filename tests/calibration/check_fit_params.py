"""UNIMPLEMENTED parity test: typed base fit arguments forwarded through calibration (`**fit_params`).

Intent: Moxie's typed extra base-fit arguments vs scikit-learn `CalibratedClassifierCV.fit(X, y,
sample_weight, **fit_params)` with routing disabled, where the base estimator's `fit` takes keyword-only
`row_factor` (per-row, length-checked) and `factor` and multiplies them into `sample_weight`. Checks
classes, exact predictions and `predict_proba` agreement across ensemble and pooled (`ensemble=False`) paths.

Scenarios:
- data: 24 rows, `labels = rows % 2`, `X = column_stack((2*labels + rows%7, rows%5))` Float64,
  `weights = 1 + (rows*5)%11`, `row_factor = (1 + (rows*2)%7).tolist()`, `factor=0.5`, cv=3
- `LinearSVC(random_state=0)` subclass, `y = 5*labels - 7` (classes [-7, -2]): weighted ensemble,
  unweighted pooled, weighted pooled
- `GaussianNB` subclass: string labels "ant"/"éland" (ensemble, weighted) with Float64 and Float32 X;
  numeric labels `2**53 + rows%2` (pooled, unweighted) with Float64 X

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- predictions and classes exact; probabilities atol=1e-7, rtol=0
- string/Float32 sklearn input atol=3e-5: Moxie widens Float32 features for this base, while sklearn's
  Float32 GaussianNB rounding changes sigmoid convergence

Native side: tests/calibration/test_fit_params.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/calibration/check_fit_params.py`.
"""
