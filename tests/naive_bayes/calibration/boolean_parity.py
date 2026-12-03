"""UNIMPLEMENTED parity test: Boolean-label weighted Naive Bayes calibration.

Intent: check that Moxie `CalibratedClassifierCV` over each Naive Bayes estimator keeps Boolean labels end to
end like sklearn `CalibratedClassifierCV(estimator, method=..., cv=2).fit(X, y_bool, sample_weight=w)`:
`classes_` and `predict` output stay dtype `bool`, and classes, predictions and `predict_proba` on a query
set agree.

Scenarios:
- estimators: GaussianNB, MultinomialNB, ComplementNB, BernoulliNB, CategoricalNB, and
  `FrozenEstimator(GaussianNB().fit(train, train_y))` ("FrozenGaussianNB")
- methods: sigmoid, isotonic; cv=2; labels y = (i % 2 == 0)
- data (shared with the other dense NB calibration parity stubs): `np.random.default_rng(1137)`; samples(n):
  label = arange(n) % 2, X = integers(0, 4, (n, 4)), X[:,0] = (integers(0,4) + label)//2, X[:,1] = (X[:,1] +
  label)//2, as Float64; drawn in order train (100), calibration X/y (80), query (24); weights = (1 + i%7)/4
  over the 80 rows
- every native case must be matched (no extra native cases)

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions: exact
- probabilities: sigmoid atol 1e-7, isotonic atol 1e-12 (native Newton vs sklearn L-BFGS stop at different
  iterates)

Native side: tests/naive_bayes/calibration/boolean_parity_runner.mojo (also exercises Boolean archive schemas)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/naive_bayes/calibration/boolean_parity.py`.
"""
