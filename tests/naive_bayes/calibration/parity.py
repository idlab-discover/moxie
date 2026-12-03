"""UNIMPLEMENTED parity test: weighted cv=2 dense Naive Bayes calibration (frozen, Float32, archives).

Intent: check Moxie `CalibratedClassifierCV` over the five dense Naive Bayes estimators against sklearn
`CalibratedClassifierCV(estimator, method=..., cv=2).fit(X, y, sample_weight=w)`: `classes_`, `predict`,
`predict_proba` on a query set, weighted `score`, and for frozen bases also the base `predict_proba`. A second
mode does the same after native archive round trips of the calibrators.

Scenarios:
- estimators: GaussianNB, MultinomialNB, ComplementNB, BernoulliNB, CategoricalNB; methods sigmoid, isotonic
- labels: float 9.0 / -3.0 (label 0 -> 9); "numeric" variants cast labels to the estimator's native label
  dtype (Gaussian float64, Multinomial int64, Complement float32, Bernoulli float64, Categorical int64)
- variants: plain Float64, /frozen (FrozenEstimator of base fitted on train), /float32 inputs, /numeric,
  /frozen_numeric, and /frozen_float32 for every estimator except GaussianNB; GaussianNB/frozen additionally
  checked as a "frozen_adapter" case
- archive mode: /archive_numeric and /frozen_archive_numeric with Float32 inputs (no score check)
- the old test fed non-frozen calibrators a column target (n, 1) outside archive mode
- data (shared with the other dense NB calibration parity stubs): `np.random.default_rng(1137)`; samples(n):
  label = arange(n) % 2, X = integers(0, 4, (n, 4)), X[:,0] = (integers(0,4) + label)//2, X[:,1] = (X[:,1] +
  label)//2, as Float64; drawn in order train (100), calibration X/y (80), query (24); weights = (1 + i%7)/4
  over the 80 rows

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions: exact; score atol 1e-15
- calibrated probabilities: sigmoid atol 1e-7 (optimizer differences), isotonic atol 1e-12
- GaussianNB with Float32 inputs: atol 3e-5 (Float32 moment accumulation and probability rounding)
- frozen base probabilities: atol 1e-12 (3e-5 for Float32 GaussianNB)

Native side: tests/naive_bayes/calibration/parity_runner.mojo (default mode) and
tests/naive_bayes/calibration/archive_parity_runner.mojo (`--archives` mode)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/naive_bayes/calibration/parity.py`.
"""
