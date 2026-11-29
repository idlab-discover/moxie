# Dense StackingRegressor

`moxie.ensemble.StackingRegressor` trains its final regressor on predictions
made for each training row by members that did not train on that row. At
inference, `transform` uses independent members fit to all training rows.
`fit_transform` returns those full-data member predictions. The final
regressor defaults to Float64 `RidgeCV`.

```mojo
from moxie.ensemble import StackingCV, StackingRegressor
from moxie.linear_model import LinearRegression
from moxie.tree import DecisionTreeRegressor

comptime Linear = LinearRegression[DType.float64]
comptime Tree = DecisionTreeRegressor[feature_dtype=DType.float64]
var model = StackingRegressor[DType.float64, Linear, Tree](
    ["linear", "tree"],
    (Linear(), Tree(max_depth=3, random_state=17)),
    cv=StackingCV(4),
    passthrough=True,
)
# _ = model.fit(X, y)
# var prediction = model.predict(X)
```

The compile-time member tuple pairs with an ordered list of names. Use
`dropped=["linear"]` to disable a slot. All members share the input dtype
(Float32 or Float64) and accept Float64 targets and predictions. Targets can
have shape `(n_samples,)` or `(n_samples, 1)`. The output predictions have shape
`(n_samples,)`. The Float64 meta-matrix has one column per active member,
followed by the input columns when `passthrough=True`. For a different final
regressor, specify its type with `Final=...` and pass its configuration as
`final_estimator`. It takes a Float64 meta-matrix and Float64 targets.

The default CV is five unshuffled KFold splits. `StackingCV` accepts a fold
count, a configured `KFold`, or a list of train/test `IndexSplit` values. Use
`StackingCV.from_cursor(splitter.split(...))` for other splitters or custom
groups. Model selection validates that the held-out indices partition the
samples and restores predictions to the original row order.
`StackingCV("prefit")` uses fitted snapshots supplied by the caller. In that
mode the final regressor trains on their in-sample predictions, so use an
independent dataset when fitting the stack to avoid leakage.

The weighted fit overload forwards Float64 row weights to compatible
members on their training folds and on the full data, and forwards all
weights to the final regressor. Prefit members are used as supplied. Fits
run serially for any nonzero `n_jobs`. Positive `verbose` prints member
progress. Inputs and outputs are native NDArrays. Fit accepts the explicit
`sample_weight` keyword and does not expose Python's metadata routing or
container selection.

`get_params` returns typed configuration, with nested configuration accessible
through the respective estimator slots. `clone` produces an unfitted stack and
unfitted members, including in prefit mode. `copy` preserves the fitted state.
The compile-time slot index in `estimators_[i]()` and
`named_estimators_[i](name)` preserves each member's type. These methods return
an owned snapshot, or `None` for a dropped slot. `final_estimator_()`,
`stack_method_()` and `n_features_in_()` expose learned state.
`get_feature_names_out()` uses the member order and appends explicit input
names or generated `x0`, `x1`, and so on for passthrough.

Run `python families/ensemble/tools/check.py stacking-regressor` from the
repository root with the locked toolchain. The test covers fitted-state
lifecycle, split rejection, weighted shuffled folds, prefit, dropped members,
a custom final regressor, pipeline composition, and strided Float32
passthrough. The diabetes comparison uses the pinned scikit-learn oracle.
It compares transforms, combined predictions, final coefficients, and R²
with absolute tolerance `1e-8` and relative tolerance `1e-9` to allow for
independent linear solves. Feature names and response methods match exactly.

The [stacking gallery](../../../notebooks/ensemble/plot_stack_predictors.ipynb)
compares three base prediction curves, a stacked prediction curve, and
the final RidgeCV coefficients on the reference gallery's synthetic data.
It also uses `DenseSupervisedAdapter` with `NamedScorer` to compare held-out
predictions and five-fold R² and mean absolute error for all four regressors.
The positive blend uses the same members with
`Final=LinearRegression[]` and
`final_estimator=LinearRegression(fit_intercept=False, positive=True)`.
Its coefficients and their sum are compared with the reference blend.

The implementation uses the model-selection row gather and held-out
prediction scatter. It writes the meta-matrix directly into one NuMojo
allocation. Numax `core.array.hstack` requires statically known matrix
dimensions. Its `concatenate_dyn` flattens the arrays. NuMojo `hstack`
takes variadic arrays and copies its operands, which would require a
temporary reshaped prediction array per member and a Float64 copy of any
Float32 passthrough data.
