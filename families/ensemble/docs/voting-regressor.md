# Dense VotingRegressor

`VotingRegressor[dtype, *Es]` fits independent native regressors on the same
training data. Supply one name for each estimator in the tuple. The tuple types
must implement `RegressorMixin` and be copyable. They share the feature dtype
(Float32 or Float64) and use Float64 targets and predictions.

```mojo
from moxie.ensemble import VotingRegressor
from moxie.linear_model import LinearRegression
from moxie.tree import DecisionTreeRegressor

comptime Linear = LinearRegression[DType.float64]
comptime Tree = DecisionTreeRegressor[feature_dtype=DType.float64]
var vote = VotingRegressor[DType.float64, Linear, Tree](
    ["linear", "tree"], (Linear(), Tree(max_depth=2, random_state=17)),
)
```

Fit borrows rank-2 features and single-output targets. A target column of shape
`(n_samples, 1)` is flattened silently. The weighted fit overload forwards a
Float64 `sample_weight` vector to each active member and raises if a member
cannot accept it. The `weights` parameter concerns prediction. Give one value
per original slot, including dropped slots. The default averages uniformly.
A zero sum of active prediction weights raises on `predict`.

`predict` returns `(n_samples,)` and `score` computes R² with optional
sample weights. `transform` and `fit_transform` return a Float64 matrix with
one unweighted prediction column per active member. Columns follow the
original slot order. `get_feature_names_out()` returns their names with a
`votingregressor_` prefix.

Use `get_params()` and `set_params(params)` for typed configuration, including
updates to individual estimators through `params.estimators[index]`. Add an
estimator's name to `params.dropped` to omit the slot on the next fit. Changing
`weights` takes effect immediately for already-fitted members. Fit replaces
learned state after all active fits succeed. Clone recursively copies
configuration and starts unfitted. `estimators_[index]()` and
`named_estimators_[index](name)` return owned snapshots, with `None` for a
dropped slot. The index is a compile-time index into the original tuple.
`n_features_in_()` reports the fitted input width.

Member fitting runs serially for all accepted nonzero `n_jobs` values.
`verbose=True` prints per-member fit time. The native API supports dense array
output and explicit sample weight forwarding. Named tables, configurable output
containers, and arbitrary metadata routing are outside this implementation.

From the repository root, use the locked toolchain to run
`python families/ensemble/tools/check.py voting-regressor`. The run checks the
native contract and a scaler pipeline, then compares member predictions,
ensemble predictions, weighted R², and names on the diabetes dataset with
scikit-learn `4358542a1bd39af2e7e1cbace8b9fed067473c5b`. Float64 tolerance is
`rtol=1e-12, atol=1e-10` to allow rounding differences in linear solves and
weighted reductions.

The [voting regression gallery](../../../notebooks/ensemble/plot_voting_regressor.ipynb)
compares the diabetes predictions from gradient boosting, a random forest,
and linear regression, then checks uniform and weighted votes.
