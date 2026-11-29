# Dense VotingClassifier

`VotingClassifier` fits independent clones of a heterogeneous, statically typed
tuple of named classifiers. Members share a Float32 or Float64 feature dtype.
Each member fits and predicts consecutive class codes in its own Int64 or
Float64 target dtype. The ensemble preserves original label values and returns
them in sorted order from `classes_()`. Set `label_dtype` for numeric labels
(Float64 by default, also Float32 or Int64), or set `string_labels=True` and
pass a `StringTarget`. Fit accepts a vector or single target column.

```mojo
from moxie.ensemble import RandomForestClassifier, VotingClassifier
from moxie.tree import DecisionTreeClassifier

comptime Tree = DecisionTreeClassifier[feature_dtype=DType.float64]
comptime Forest = RandomForestClassifier[feature_dtype=DType.float64]
var weights: List[Float64] = [2.0, 5.0]
var vote = VotingClassifier[DType.float64, Tree, Forest, label_dtype=DType.int64](
    ["tree", "forest"],
    (Tree(max_depth=1, random_state=17), Forest(random_state=21)),
    voting="soft",
    weights=weights^,
)
```

Hard voting is the default. It counts weighted votes, breaking ties in favor
of the lowest class code. Soft voting averages probabilities and requires each
active member to implement `ProbabilityPredictor`. A member may return a
Float64 or Float32 probability matrix or a single-element list containing
the Float64 matrix, as decision trees do. `predict_proba` returns a Float64
matrix with one column per class and raises in hard mode. A zero sum of
active soft voting weights raises. `has_predict_proba()` reports whether soft
voting is enabled, including before fit. Numeric voters expose their label
dtype through `NumericClassifierClasses` for consumers such as
`FixedThresholdClassifier`. The voting weights have one entry per
original tuple slot. The separate `sample_weight` argument to `fit` is a
Float64 vector forwarded to active members with a compatible weighted fit.
`score` returns accuracy with optional sample weights.

The runtime voting mode determines which arm of the result of `transform`
and `fit_transform` to access. Use `result[NDArray[DType.int64]]` in hard
mode for the `(samples, active_members)` matrix of encoded predictions. Use
`result[NDArray[DType.float64]]` in soft mode for the unweighted probability
outputs, flattened to `(samples, active_members * classes)` by default or
shaped `(active_members, samples, classes)` with `flatten_transform=False`.
Feature names use the `votingclassifier_` prefix. Feature names are available
for hard voting and flattened soft transforms.

Use `get_params()` and `set_params(params)` to update configuration. Add names
to `params.dropped` to omit those members on the next fit.
`estimators_[index]()` and `named_estimators_[index](name)` return owned fitted
members or `None` by original compile-time tuple slot. Fit commits the learned
class domain and members after every active fit succeeds. Clone starts
unfitted. Fitted members expose the internal class codes and `classes_()`
maps each code to its original label. The native API uses this mapping in
place of a separate `le_` object.

Member fitting is serial for accepted nonzero `n_jobs` values.
`verbose=True` prints per-member fit time. The API supports dense arrays
and explicit sample weight forwarding. Named tables, configurable output
containers, and arbitrary metadata routing are unavailable.

Run `python families/ensemble/tools/check.py voting-classifier` from the
repository root with the locked toolchain. The contracts cover lifecycle,
strided features, label dtypes, fitted inspection and a scaler pipeline.
Iris parity compares labels, predictions, transforms, probabilities, weighted
accuracy and names with scikit-learn `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
Float64 tolerance is `rtol=1e-12, atol=1e-12` to allow rounding in weighted
reductions. Label codes, predictions and names are compared exactly.

The [noisy XOR gallery](../../../notebooks/ensemble/plot_voting_decision_regions.ipynb)
compares the original spline and Nyström pipelines, their weighted probability
surfaces, and predictions from `FixedThresholdClassifier` at 0.7. Run it with
`python tools/run_notebooks.py notebooks/ensemble/plot_voting_decision_regions.ipynb`
in the notebook environment.

Aggregation uses bounded-memory loops over NuMojo storage. Numax
`stats.statistics.average(xs, weights)` requires matched tensor shapes and
reduces to a scalar. Soft voting combines one member's matrix at a time,
using a single weight per member. Hard voting uses a reusable count vector
because scikit-learn's per-row `bincount` range ends at the highest predicted
code. This range affects which zero-count classes can win with negative
weights. Numax `core.rowwise.argmax_all` skips NaNs, so the vote uses
NumPy's first-NaN and first-maximum ordering directly.
