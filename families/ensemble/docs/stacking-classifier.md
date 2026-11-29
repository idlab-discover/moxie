# Dense StackingClassifier

`StackingClassifier` trains a final classifier on held-out responses from
named members. It fits a separate member on all training rows for inference.
`transform` and `fit_transform` use the full-data members. The default final
classifier is Float64 `LogisticRegression`.

```mojo
from moxie.ensemble import StackingCV, StackingClassifier
from moxie.linear_model import LogisticRegression
from moxie.tree import DecisionTreeClassifier

comptime Linear = LogisticRegression[]
comptime Tree = DecisionTreeClassifier[feature_dtype=DType.float64]

var model = StackingClassifier[DType.float64, Linear, Tree](
    ["linear", "tree"],
    (Linear(), Tree(max_depth=3, random_state=17)),
    cv=StackingCV(5),
    passthrough=True,
)
# _ = model.fit(X, y)
# var prediction = model.predict(X)
```

The tuple specifies member types at compile time and names at construction.
Supply `dropped=["tree"]` to disable a slot. Members share a Float32 or Float64
feature type and accept numeric class codes as Int64, Float32, or Float64 arrays
or lists. The stack accepts a single classification target, as a rank-one or
one-column NDArray, or as a `StringTarget` with `string_labels=True`.
`label_dtype` defaults to Int64. Fitting encodes labels in sorted order and
`predict` restores their original type and values. Use `Final=...` with
`final_estimator` to supply a different classifier that accepts Float64 features
and numeric class codes. Probability and decision methods follow the final
classifier's declared capabilities. `predict_proba` returns a Float64 matrix
in class order.

`stack_method="auto"` selects `predict_proba`, `decision_function`, or
`predict` for each active member, in that order. It respects a member's
configuration-dependent probability availability. You can request one method
for all members. Binary probability responses contribute the second class
column. Other matrices contribute all columns. The transform returns a Float64
matrix and appends original features when `passthrough=True`. The feature name
method takes optional input names for those appended columns.

The default CV uses five unshuffled stratified folds. A fold count selects
stratified folds as well. `StackingCV` also accepts an explicit
`StratifiedKFold`, `KFold`, or a list of `IndexSplit` values. Use
`StackingCV.from_cursor` to supply a different splitter's partitions. Members
whose response columns need alignment when a fold omits classes must expose
`ClassifierClasses`. A prefit stack uses the supplied fitted member snapshots
and their responses directly. Use independent training data for the final
classifier in that mode to avoid leakage. When stacking prefit probabilities,
use members with the same sorted class domain as the supplied target.

The weighted fit overload slices Float64 row weights for member training and
passes all weights to the final classifier. Weights are converted for members
with a Float32 weight type. A weighted call raises for active estimators that
lack the weight capability. Prefit members skip training. Fits run serially
for any nonzero `n_jobs`, and positive `verbose` prints member progress.
Metadata routing and configurable output containers are outside this native API.

`get_params` and `set_params` use a typed configuration record. `copy`
preserves fitted snapshots and `clone` recursively clears learned state.
`estimators_[i]()` and `named_estimators_[i](name)` return owned fitted
snapshots and return `None` for dropped slots. `classes_()`,
`final_estimator_()`, `stack_method_()`, and `n_features_in_()` expose
learned state. A failed refit preserves the last successful fit.

Run `python families/ensemble/tools/check.py stacking-classifier` from the
root with the locked toolchain. The check compares Iris transforms, class
predictions, probabilities, decision scores, accuracy, methods, and names
against the pinned scikit-learn build. Relative and absolute tolerances of
`2e-5` account for stopping and arithmetic differences in the independent
logistic and SVM solvers. Predictions, methods, and names compare
exactly.

The implementation uses model-selection row gathering, response alignment, and
out-of-fold scatter. It fills the final NuMojo matrix directly from response
arrays and the original strided inputs. Numax `core.array.hstack` requires
static matrix dimensions, and `concatenate_dyn` flattens arrays. NuMojo
`hstack` would also require materializing the sliced binary probability
columns and converting passthrough data before concatenation.
