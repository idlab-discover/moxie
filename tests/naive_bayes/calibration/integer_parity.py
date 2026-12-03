"""UNIMPLEMENTED parity test: native integer-label weighted Naive Bayes calibration across integer widths.

Intent: check that Moxie `CalibratedClassifierCV` preserves native integer label dtypes (including extreme
values not representable in Float64) like sklearn `CalibratedClassifierCV(estimator, method=..., cv=2)` fitted
with `sample_weight`: `classes_`/`predict` keep the label dtype, and predictions, `predict_proba` and weighted
`score(X, y, sample_weight)` agree.

Scenarios:
- GaussianNB x {int8, int16, int32, int64, uint8, uint16, uint32, uint64} x {sigmoid, isotonic}
- MultinomialNB, ComplementNB, BernoulliNB, CategoricalNB, FrozenEstimator(GaussianNB fitted on train) with
  uint64 labels x {sigmoid, isotonic}
- `make_pipeline(MinMaxScaler(), GaussianNB().set_fit_request(sample_weight=True))` uint64, sigmoid, with
  metadata routing enabled
- labels: (min, max) of the dtype, except uint64 -> (max-1, max) and int64 -> (2**53, 2**53+1); target =
  classes[label]; the old test fed non-frozen estimators a column target (n, 1) and score a column target
- data (shared with the other dense NB calibration parity stubs): `np.random.default_rng(1137)`; samples(n):
  label = arange(n) % 2, X = integers(0, 4, (n, 4)), X[:,0] = (integers(0,4) + label)//2, X[:,1] = (X[:,1] +
  label)//2, as Float64; drawn in order train (100), calibration X/y (80), query (24); weights = (1 + i%7)/4
  over the 80 rows

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions: exact (native emitted predictions as prediction == classes[1])
- probabilities: sigmoid atol 1e-7, isotonic atol 1e-12 (native Newton vs sklearn L-BFGS iterates)
- score: atol 1e-15

Native side: tests/naive_bayes/calibration/integer_parity_runner.mojo, built once per `-D
NB_INTEGER_CALIBRATION_CASE=<id>` (several binaries; their case sets must be disjoint and jointly complete)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/naive_bayes/calibration/integer_parity.py`.
"""
