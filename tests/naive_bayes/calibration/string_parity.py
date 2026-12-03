"""UNIMPLEMENTED parity test: string-label (`StringTarget`) Naive Bayes calibration, binary and multiclass.

Intent: check Moxie `CalibratedClassifierCV` with native string labels against sklearn
`CalibratedClassifierCV(estimator, method=..., cv=2).fit(X, y_str, sample_weight=w)`: `classes_` order,
`predict`, `predict_proba` and weighted `score` on a held-out query set (labels compared via their vocabulary
index).

Scenarios:
- vocabulary ["éclair", "ant", "zebra"] (non-ASCII, unsorted, so class order is lexicographic, not insertion
  order)
- estimators with feature dtype: GaussianNB f64, MultinomialNB f64, ComplementNB f32, BernoulliNB f64,
  CategoricalNB f32
- binary (2 classes) and multiclass (3 classes); methods sigmoid, isotonic, temperature; plain and /frozen
  (FrozenEstimator of the base fitted on train)
- data: `default_rng(1137)`; samples(n, k): y = arange(n) % k, X = integers(0, 4, (n, 4)) with cols 0,1 = (x +
  y)//2; train 120, calibration 90, query 30 per case (binary drawn before multiclass); weights = (1 + i%7)/4
  for both calibration and query rows
- the old test fed plain sigmoid/isotonic a column target (n, 1); score used a column query target

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions, score: exact
- probabilities: isotonic atol 1e-12 (reduction/interpolation rounding only); sigmoid and temperature atol
  1e-7 (optimizer rounding)

Native side: tests/naive_bayes/calibration/string_parity_runner.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/naive_bayes/calibration/string_parity.py`.
"""
