# Dense BaggingClassifier

`BaggingClassifier` fits independent classifiers on draws of rows and
features. It averages member probabilities when available and counts votes
from members that only predict labels. The default member is a
`DecisionTreeClassifier`.

```mojo
from moxie.ensemble import BaggingClassifier

var model = BaggingClassifier[label_dtype=DType.int64](
    n_estimators=20, max_samples=0.7, max_features=0.75,
    oob_score=True, random_state=42,
)
_ = model.fit(X, y)
var probabilities = model.predict_proba(X_test)
var classes = model.classes_()
var sampled_rows = model.estimators_samples_()
```

Features are rank-two NuMojo Float64 arrays by default. Select
`feature_dtype=DType.float32` for Float32 features. Labels are Float64 arrays
by default. Set `label_dtype` to Int64 or Float32, or
`string_labels=True` for `StringTarget`. Fit accepts one target as a vector or a
one-column matrix. Predictions are vectors with the fitted label type.
Probabilities and log probabilities are Float64 matrices with one column per
sorted class. Ties select the first class. A numeric `ColumnTable` fit records
`feature_names_in_`. Named inference checks names and order. Matrix inputs use
positional features.

Pass a native classifier as the first constructor argument. Its input, target,
and prediction types must match the bagger's types. Set the `E` type parameter
explicitly when specializing the feature or label types for a custom member.
Members receive labels in the caller's domain. Built-in decision trees supply
their fitted class order directly. Other probabilistic members implement
`ClassifierClasses` so the bagger can align probability columns when a draw
omits a class. Use `ProbabilityAvailability` for configuration-dependent
probabilities. `decision_function` is available through the native
`DecisionFunction` capability of the member and averages responses with the
same shape. Response arrays are Float64, with supported Float32 member
responses widened on entry.

The bagger's `sample_weight` configures row draw probabilities. A fractional
`max_samples` scales the weight sum when weights are supplied. Members
accepting dense Float32 or Float64 weights train on row multiplicities.
Other members receive gathered rows, including duplicates. Feature draws
precede row draws. Built-in tree members and members implementing
`SeededEstimator` receive member-specific seeds.

An integer seed resets the stream on each fit. With `random_state=None`, fit
uses the process-wide stream. Use `fit_with_random_state(X, y, rng)` to borrow
a mutable stream for one fit. Warm starts preserve fitted members and require
the same classes and feature width. A successful ordinary fit replaces the
learned state. `clone(model)` copies configuration, and `model.copy()` copies
fitted state. Update configuration with the typed `get_params()` and
`set_params(params)` record or keyword updates as in
[BaggingRegressor](bagging-regressor.md).

`estimators_` is a native list for iteration. `len(model)` and `model[i]`
expose fitted members. `estimators_samples_()` replays the latest fit batch
from owned seeds and weights. `estimators_features_` covers the full ensemble.
`oob_decision_function_` and `oob_score_` are optionals. OOB classification
normalizes each row's class totals. Rows without OOB votes have NaN
probabilities, emit a warning, and use the first class for OOB accuracy.
The bagger records warnings in `warnings_` and prints them to stderr.

Fit and inference run serially for any nonzero `n_jobs`. Training prints
member progress for `verbose > 1`. The native API uses typed fit and inference
signatures in place of Python keyword metadata routing.

Run `python families/ensemble/tools/check.py bagging-classifier` with the locked
toolchain. The tests cover typed labels, named and strided inputs, cloning,
refits, sampling, and composition. The parity driver checks classes, member
seeds, both axes of sampling, RNG advancement, predictions, probabilities,
log probabilities, OOB output, and averaged ridge classifier margins against
pinned scikit-learn. Discrete values compare exactly. Float64 comparisons use
absolute and relative tolerances of `1e-12` for reductions and linear solves.
