# Dense BaggingRegressor

`BaggingRegressor` fits independent clones on randomly selected rows and
features, then averages their predictions in member order. Its default
member is `DecisionTreeRegressor`.

```mojo
from moxie.ensemble import BaggingRegressor

var model = BaggingRegressor(
    n_estimators=20, max_samples=0.7, max_features=0.75,
    oob_score=True, random_state=42,
)
_ = model.fit(X, y)
var prediction = model.predict(X_test)
var sampled_rows = model.estimators_samples_()
```

Features are rank-two NuMojo Float64 arrays by default. Use
`BaggingRegressor[DType.float32]` for Float32 features. Targets and predictions
are Float64. A vector or one-column target produces a vector prediction.
A multiple-column target produces a matrix if the member supports multiple
outputs. OOB regression requires one output. A numeric `ColumnTable` records
`feature_names_in_` and checks names and order on named inference. Matrix
inputs use positional features. Successful matrix fits clear stored names.

Use a typed regression estimator as the first constructor argument. Its input
type must match the bagger's, and its target and prediction types must be
Float64 arrays. Each fitted member gets a distinct seed from its member stream
for the built-in decision trees and for estimators implementing
`moxie.ensemble._engine_api.SeededEstimator`. Fit uses row multiplicities with
members accepting Float32 or Float64 dense sample weights. Other members get
physically gathered rows, including duplicates. The bagger's own
`sample_weight` sets sampling probabilities. A fractional `max_samples`
scales the weight sum when weights are supplied. Feature draws precede row
draws, and the indices preserve order and duplicates.

An integer seed resets the stream on each fit. With `random_state=None`, fit
advances Moxie's process-wide random stream. To borrow a mutable stream, pass it
to `fit_with_random_state(X, y, rng)` for the duration of that call. Use
`get_params()` and `set_params(params)` to edit the typed configuration. For
keyword updates, wrap count or fraction values in
`moxie.ensemble._sampling.MaxSamples` or `std.utils.Variant[Int, Float64]`
for `max_samples` or `max_features`, respectively. `clone(model)` preserves
configuration and clears learned state. `model.copy()` copies fitted state.

In a warm start, increase `n_estimators` to append members. Sample indices are
replayed from the latest batch, matching the pinned reference. Feature indices
and fitted estimators cover the full ensemble. Sample weights are snapshotted
for replay. The fit preserves the previous learned state if training fails.
`estimators_` is a native list for iteration. `len(model)` and `model[i]`
also expose fitted members. OOB results are optionals. Rows with no OOB votes
receive zero and trigger a warning. Warnings print to stderr and are available
through `warnings_`.

Fit and prediction run serially for any nonzero `n_jobs`. Detailed training
progress is printed for `verbose > 1`. The native API uses typed fit and predict
signatures. Python's arbitrary keyword metadata routing is outside that API.

Run `python families/ensemble/tools/check.py bagging-regressor` with the locked
toolchain. The focused checks compile the public API, exercise lifecycle and
composition, and compare member features, bootstrap or pasting rows, out-of-bag
results, predictions, R², and borrowed-stream advancement with pinned
scikit-learn. Indices and RNG draws compare exactly. Floating-point comparisons
use absolute and relative tolerances of `1e-12` for arithmetic and reduction
order differences. The feature gather uses a single result allocation for
rectangular, possibly strided inputs. Model selection's two-axis
`select_rows` requires a square pairwise matrix. NuMojo `take` materializes
contiguous backing inputs and would need separate axis passes for a block.
