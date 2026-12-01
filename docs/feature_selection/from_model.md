# SelectFromModel

`SelectFromModel` fits a cloned estimator or reads a prefitted one, then selects
features by their importances. It delegates optimization to the wrapped model.
The family supplies adapters for the live dense Lasso, ElasticNet, LinearRegression,
BayesianRidge, Ridge, RidgeCV, RidgeClassifier, RidgeClassifierCV, MultiTaskLasso, MultiTaskElasticNet,
Lars, LarsCV, LassoLars, LassoLarsCV, LassoLarsIC, OrthogonalMatchingPursuit,
OrthogonalMatchingPursuitCV, LinearSVC, LinearSVR, LogisticRegression,
LogisticRegressionCV, DecisionTreeClassifier, RandomForest and ExtraTrees
classifiers and regressors, and IncrementalPCA implementations. It also
supplies adapters for the linear-kernel variants of SVC, NuSVC, SVR and NuSVR.
Both Float32 and Float64 features are supported.

```mojo
from moxie.linear_model import Lasso
from moxie.feature_selection import SelectFromModel, LassoImportance, ModelThreshold, MaxFeatures

var selector = SelectFromModel(
    LassoImportance(Lasso(alpha=0.1)),
    threshold=ModelThreshold(String("1.25*mean")),
    max_features=MaxFeatures(5),
)
selector.fit(X, y.copy())
var selected = selector.transform(X)
```

Run the complete example in `examples/feature_selection/from_model.mojo` against the assembled
`builds/deps` namespace. The adapters delegate fitting to the current
`moxie.linear_model` implementations.

## LinearSVR

Use `LinearSVRImportance` to expose the native regressor's fitted coefficients
to SelectFromModel, RFE and RFECV.

```mojo
from moxie.feature_selection import (
    DenseSupervisedCV, LinearSVRImportance, RFECV, SelectFromModel, SequentialCV,
)
from moxie.svm import LinearSVR

comptime E = LinearSVRImportance[DType.float32]
var selector = SelectFromModel(E(LinearSVR(random_state=11)))
var search = RFECV[DenseSupervisedCV[E, E.dtype]](
    E(LinearSVR(random_state=11)), cv=SequentialCV(3),
)
```

The adapter dtype defaults to Float64 and applies to features, the one-dimensional
target and optional sample weights. Float32 values are widened for native
LinearSVR operations. Transformed features retain the input dtype. Predictions, scores
and the coefficients used for selection retain Float64 precision. Both
`"auto"` and `"coef_"` work. Use `selection_importances()` for an owned Float64
coefficient vector and `feature_importances()` for an owned input-dtype vector.

Run `python tests/feature_selection/parity_linear_regression_importance.py --linear-svr`
after assembling `builds/deps`. The check covers exact supports, rankings and
CV feature counts, and compares coefficients, predictions and scores to the
pinned scikit-learn reference with absolute and relative tolerances of
`1e-7` for native and reference solver rounding.

## Linear-kernel SVR and NuSVR

`SVRImportance` and `NuSVRImportance` expose the native regressors' linear
coefficients to SelectFromModel, RFE and RFECV.

```mojo
from moxie.feature_selection import DenseSupervisedCV, RFECV, SVRImportance, SequentialCV
from moxie.svm import SVR

comptime E = SVRImportance[DType.float32]
var search = RFECV[DenseSupervisedCV[E, E.dtype]](
    E(SVR(kernel="linear")), cv=SequentialCV(3),
)
```

The adapter dtype defaults to Float64 and determines the dtype of features,
sample weights, and transformed features. With Float32 features the adapter
widens features and weights for the native solver. Targets are rank-one Float64
arrays in both cases, and predictions and scores use Float64. Use `"auto"`
or `"coef_"` as the importance getter. Selection uses the owned Float64
coefficient matrix returned by `selection_importances()` with shape
`(1, n_features)`. The public `importances()` and `feature_importances()`
accessors return that matrix in the adapter dtype. Accessing coefficients for
a fitted nonlinear kernel raises, so choose `kernel="linear"` when constructing
the regressor for selection.

After assembling `builds/deps`, run
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u tests/feature_selection/parity_svr_importance.py`.
The check compares support, rankings and CV feature counts exactly. It compares
coefficients, predictions and scores with absolute tolerance `3e-6` and
relative tolerance `3e-5` for solver and Float32 rounding.

## Selection and lifecycle

Defaults match sklearn: `threshold=None`, `prefit=False`, `norm_order=1`,
`max_features=None` and `importance_getter="auto"`. Native `MaxFeatures()`
represents None; `MaxFeatures(k)` represents a nonnegative integer. Values above
the input feature count are accepted and capped by the available columns.
Ties for the limit prefer earlier columns, and retained columns preserve their
original order. Features equal to the threshold are retained.

Thresholds accept `ModelThreshold(Float64(...))`, `"mean"`, `"median"`, and
scaled strings such as `"1.25*mean"`, wrapped as above. The default is `1e-5`
for Lasso, LassoLars, LassoLarsCV, LassoLarsIC, ElasticNet whose `l1_ratio`
is close to one, and LinearSVC
with `penalty="l1"`. LogisticRegression uses scikit-learn’s threshold heuristic
based on the configured penalty and L1 ratio. The usual L2 configuration
and other supplied models use the mean.
Vector importances use absolute values. Matrix coefficients use column norms:
nonzero integer orders and positive/negative infinity are supported. NaNs and
infinities in importances follow the reference aggregation/mask behavior.

Ordinary fit clones constructor configuration, so the supplied model is not
fitted or mutated, and repeated fits discard previous learned state, including
warm-start coefficients. `prefit=True` allows support/transform immediately when
the supplied model is fitted. Calling fit in that mode copies fitted state and
ignores training values/targets/weights. Learned accessors such as `threshold_()`
and `estimator_()` require fit or partial fit even in prefit mode. Copies returned by accessors
own their state. Failed fits preserve previously committed native state.

`set_params(threshold=...)` recalculates support without refitting. `get_params()`
and `set_params(params)` use `SelectFromModelParams`, including typed nested
estimator configuration. `clone(selector)` recursively clones the constructor
estimator and is unfitted; cloning a prefit selector does not retain its fitted
model. Use `fit_named(X, y, names)` for native string feature names.

Array-valued `sample_weight` is forwarded by the fit overload to the real
estimator. Scalar weights currently have no selector overload. Transform and
inverse-transform use `SelectionState` and return owned arrays in the input
dtype, including empty-column selections. Negative strides are supported.
Inverse input requires at least one feature and finite values, matching the
shared selector contract.

## Routed sample weights

`SelectFromModel` reads the fit request of an adapter implementing
`FitMetadataRequestProvider` or `FitScoreMetadataRequestProvider`.
`LinearSVCImportance` exposes the wrapped model's requests and preserves them
when cloned. Set the request on the model before constructing the adapter.

```mojo
import numojo as nm
from moxie.feature_selection import LinearSVCImportance, SelectFromModel
from moxie.svm import LinearSVC

var model = LinearSVC[String](dual=False)
_ = model.set_fit_request(sample_weight="selector_weights")
var selector = SelectFromModel(LinearSVCImportance(model^))
var metadata = Dict[String, nm.NDArray[DType.float64]]()
metadata["selector_weights"] = weights.copy()
_ = selector.fit(X, y.copy(), metadata=metadata)
```

The typed dictionary opts into routing for that call. Its values use the
selector's input dtype. Direct array or `ColumnTable` fit and array
`fit_transform` accept this dictionary. Direct fit rejects unused keys and
raises `UnsetMetadataPassedError` for a supplied standard key with an unset
request. A prefit selector copies the fitted adapter and ignores training
metadata. A supervised Pipeline can pass a shared dictionary to this selector
as a training step and route a different alias to its final estimator.
`get_fit_weight_requests()` exposes the child request as an owned snapshot.

When SelectFromModel is the final step of a `TransformerPipeline`, pass
the fit-weight dictionary to `fit`, `fit_transform`, `fit_transform_table`
or `fit_transform_output`. The pipeline validates the keys and the selector
consumes its own request. Training projections use the result of that fit.
The configured output method can return a dense array or a native
`ColumnTable`, depending on `set_output`.

Run `python tests/feature_selection/parity_linear_svc.py --select-from-model-only`
against the pinned scikit-learn build after assembling `builds/deps`. The
fixtures check direct and composed routing, Float32 and Float64 fit,
transformed features and learned coefficients.

## Typed extensions

`SelectionEstimator` extends the family's `ImportanceProvider` and base estimator
contracts. An adapter supplies cloning, fitting, feature count, raw importances,
and the default-threshold and NaN policies. The supplied `LassoImportance`,
`ElasticNetImportance`, `LinearRegressionImportance`, `BayesianRidgeImportance`
and `RidgeImportance` own a fitted or unfitted model in `.model`. Their
`"auto"` and `"coef_"` getters return a copy of its coefficients. The default
threshold for LinearRegression, BayesianRidge and Ridge is the mean of the
aggregated importances, as in sklearn.
Other getter strings fail clearly. An adapter
for an estimator exposing both attributes must prefer `coef_` for `"auto"`.
Custom getter logic belongs in a typed adapter's `importances` method; Python
attribute paths and dynamic callable objects are not interpreted.
An adapter with importances in a different dtype from its inputs can declare
`selection_importance_dtype` and override `selection_importances(getter)` for
`SelectFromModel`, `RFE`, and `RFECV`. The recursive selectors square and rank
importances in that dtype.

### Least-angle regressors

Wrap `Lars` in `LarsImportance` or `LassoLars` in `LassoLarsImportance`.
For models that choose the regularization parameter by cross-validation, wrap
`LarsCV` in `LarsCVImportance` or `LassoLarsCV` in `LassoLarsCVImportance`.
`LassoLarsICImportance(LassoLarsIC[DType.float64](criterion="bic"))` adapts
a model that selects its alpha by AIC or BIC.
All five adapters work with SelectFromModel, RFE, and
`RFECV[DenseSupervisedCV[Adapter, Adapter.dtype]]`. The model and selector
share the Float32 or Float64 dtype. Specify the model's dtype when
constructing it, for example `LarsImportance(Lars[DType.float64]())`.
The adapters return owned coefficients with the estimator's vector or
matrix shape through `"auto"` and `"coef_"`.
Lars and LarsCV default to mean importance. LassoLars, LassoLarsCV, and
LassoLarsIC default to `1e-5`. LassoLarsIC takes a single target. If any fit
has at most `n_features + int(fit_intercept)` training rows, supply
`noise_variance` on the underlying model. This includes training folds in RFECV.
The CV models take a single target and keep their own fold
configuration when RFECV fits them within its outer folds. Use `LinearCV` for
the inner folds and `SequentialCV` for the outer folds.
Fitting is unweighted. Passing `sample_weight` to fit raises a `ValueError`.
RFE and RFECV accept a typed weight array when scoring R².
Use `.model` to access the underlying model in an owned fitted adapter.

After assembling `builds/deps`, run
`python tests/feature_selection/parity_least_angle_importance.py` in the pinned
oracle environment. The runner checks Lars, LarsCV, LassoLarsCV, and LassoLarsIC
with a vector target and LassoLars with multiple targets in both dtypes.
Pass `--lasso-lars-ic-only` to check the AIC and BIC fixtures alone.
The runner compares masks and rankings exactly and checks selected alphas, coefficients,
predictions, weighted scores, and serial and parallel RFECV.
Numerical tolerances account for solver and reduction rounding
with `rtol=5e-5, atol=3e-6` for Float32 and `rtol=1e-9, atol=1e-10` for Float64.

### Orthogonal matching pursuit

Wrap the native regressors with
`OrthogonalMatchingPursuitImportance(OrthogonalMatchingPursuit[DType.float64]())`
or `OrthogonalMatchingPursuitCVImportance(OrthogonalMatchingPursuitCV[DType.float64](cv=OMPCV(3)))`.
The adapters infer Float32 or Float64 from the model and work with
SelectFromModel, RFE, and `RFECV[DenseSupervisedCV[Adapter, Adapter.dtype]]`.
Both `"auto"` and `"coef_"` return owned coefficients. OrthogonalMatchingPursuit
preserves the model's vector or multi-output matrix shape. Both adapters use
mean importance as the default SelectFromModel threshold.

OrthogonalMatchingPursuitCV requires one target and at least two input
features. Set `min_features_to_select=2` or higher in RFECV and keep at least
two features in RFE. Use `OMPCV` for the estimator's inner folds and
`SequentialCV` for RFECV's outer folds. Use the model's default
`max_iter` during elimination so each inner fit adapts to its feature count.
An explicit OrthogonalMatchingPursuit coefficient count must fit the smallest
subset evaluated. Fitting is unweighted. RFE and RFECV accept optional
same-dtype weights when scoring R².

After assembling `builds/deps`, run
`python tests/feature_selection/parity_omp_importance.py` in the pinned oracle
environment. It compares supports and rankings exactly and checks coefficient
shapes and dtypes, thresholds, predictions, weighted R² and nested CV scores.
It uses `rtol=5e-5, atol=3e-6` for Float32 and `rtol=1e-9, atol=1e-10` for
Float64 to allow for solver and reduction rounding.

### Multi-task regressors

Wrap `MultiTaskLasso` in `MultiTaskLassoImportance` or
`MultiTaskElasticNet` in `MultiTaskElasticNetImportance`. The same
adapter works with SelectFromModel, RFE, and
`RFECV[DenseSupervisedCV[Adapter, Adapter.dtype]]`. Features, matrix targets,
predictions, and optional sample-weight vectors share the model's Float32 or
Float64 dtype. The adapter owns the model and returns a copy of its
`(tasks, features)` coefficient matrix for `"auto"` and `"coef_"`.

SelectFromModel aggregates each column across targets using `norm_order`.
Its default threshold is `1e-5` for MultiTaskLasso and the mean importance
for MultiTaskElasticNet, including when `l1_ratio=1`. RFE and RFECV sum
the squared coefficients across targets when ranking columns.

After assembling `builds/deps`, run
`python tests/feature_selection/parity_multitask_importance.py` in the pinned
oracle environment. The runner checks masks and rankings exactly for both
models and both dtypes. It also checks strided inputs, weighted fits and
scores, and serial and parallel RFECV. It compares numerical outputs with
`rtol=5e-5, atol=3e-6` for Float32 and `rtol=3e-8, atol=2e-9` for Float64
to account for solver and reduction rounding.

### Cross-validated logistic regression

Wrap `LogisticRegressionCV` in `LogisticRegressionCVImportance(model)` for
SelectFromModel, RFE, or `RFECV[DenseSupervisedCV[Adapter, Adapter.dtype]]`.
Each selector fit uses the model's configured inner CV. Use Float32 or Float64
features and weights, with the model's native numeric label dtype. The adapter
reads an owned coefficient matrix through `"auto"` or `"coef_"`. RFE and RFECV
forward class labels, decisions, probabilities, log probabilities, and scores.
When the model has a typed custom scorer, the adapter carries its scorer type
and configuration through fit, score, and clone.

With the default threshold, the support mask uses `1e-5` if the fitted model's
`l1_ratio_` is close to one and the mean importance otherwise. Like pinned
scikit-learn, `threshold_()` uses the constructor estimator's fitted ratio
when available. After an ordinary fit with an unfitted constructor estimator,
the reported threshold is the mean even when the fitted model's mask uses
`1e-5`. The typed adapter reads Moxie's scalar `l1_ratio_`.

After assembling `builds/deps`, run
`python tests/feature_selection/parity_logistic_importance.py --cv` in the
source-built oracle environment described below. The runner checks Float32
multinomial L2 and Float64 binary L1 selection, weighted fitting and scoring,
and nested RFECV results. Masks, rankings, dimensions, and class labels compare
exactly. Coefficients and prediction responses use absolute and relative
tolerances of `1e-5` for Float32 and `1e-6` for Float64 to allow for arithmetic
and solver termination differences.

### Typed coefficient accessors

For a supervised dense estimator with fitted coefficients, bind a function with
`coefficients=` on `DenseFeatureImportance`. Use the same adapter with
SelectFromModel, RFE, or RFECV. The function receives the fitted model and
returns an owned NuMojo coefficient vector `(n_features,)` or matrix
`(n_outputs, n_features)`. This example reads the fitted coefficients of
`LinearRegression`.

```mojo
import numojo as nm
from moxie.feature_selection import DenseFeatureImportance, SelectFromModel
from moxie.linear_model import LinearRegression

comptime Model = LinearRegression[DType.float64]

def coefficients(model: Model) raises -> nm.NDArray[DType.float64]:
    return model.coef_.copy()

comptime Adapter = DenseFeatureImportance[Model, DType.float64, coefficients=coefficients]
var selector = SelectFromModel(Adapter(Model()), importance_getter="coef_")
```

The compile-time accessor replaces scikit-learn's Python callable or attribute
lookup. Both `"auto"` and `"coef_"` select it. The same feature-width axis is
used for vectors and matrices, and the selectors aggregate the matrix across
outputs. Coefficients default to the input dtype. Pass
`coefficient_dtype=DType.float64` for a Float64 accessor on Float32 inputs so
selection retains the wider precision. The default threshold is the mean.
Pass `l1_default=` with a function from the model to `Bool` to request the
`1e-5` threshold when its configuration qualifies for the L1 default.

### LassoCV and ElasticNetCV

`LassoCVImportance[dtype](model)` and `ElasticNetCVImportance[dtype](model)`
use native dense Float32 or Float64 coefficients. Use the same dtype for
features, the single target and optional sample weights. Each RFE and RFECV
refit runs the wrapped estimator's inner cross-validation on the current
feature subset. Import the estimator from `moxie.linear_model` and pass it
through the typed adapter.

```mojo
from moxie.feature_selection import ElasticNetCVImportance, SelectFromModel
from moxie.linear_model import ElasticNetCV

comptime Adapter = ElasticNetCVImportance[DType.float32]
var selector = SelectFromModel(Adapter(ElasticNetCV[DType.float32](alphas=30, cv=3)))
_ = selector.fit(X, y.copy(), sample_weight=weights)
var selected = selector.transform(X)
```

With the default threshold, LassoCV uses `1e-5`. ElasticNetCV uses
`1e-5` when its fitted `l1_ratio_` is close to `1`, and the mean absolute
coefficient otherwise. As in scikit-learn, `threshold_()` uses the configured
estimator's penalty information and the fitted coefficients. For an initially
unfitted ElasticNetCV template whose fitted clone chooses `l1_ratio_=1`,
`threshold_()` therefore reports the mean while the support mask uses `1e-5`.

The focused parity commands are
`python tests/feature_selection/parity_linear_regression_importance.py --lasso-cv`
and `python tests/feature_selection/parity_linear_regression_importance.py --elastic-net-cv`.
They compare masks, rankings, the selected alpha and ratio, coefficients,
predictions and RFECV results against the pinned reference. Coefficient and
score comparisons allow coordinate-solver and reduction rounding of
`3e-4` for Float32 and `1e-7` for Float64.

### MultiTaskLassoCV and MultiTaskElasticNetCV

Use `MultiTaskLassoCVImportance[dtype](model)` or
`MultiTaskElasticNetCVImportance[dtype](model)` for SelectFromModel, RFE,
and RFECV. Pass a target matrix of shape `(n_samples, n_tasks)` and optional
sample weights in the feature dtype. The adapters expose an owned coefficient
matrix of shape `(n_tasks, n_features)`. RFE and RFECV rerun the model's
inner CV for each feature subset.

```mojo
from moxie.feature_selection import MultiTaskLassoCVImportance, SelectFromModel
from moxie.linear_model import MultiTaskLassoCV

comptime Adapter = MultiTaskLassoCVImportance[DType.float32]
var selector = SelectFromModel(Adapter(MultiTaskLassoCV[DType.float32](alphas=30, cv=3)))
_ = selector.fit(X, y.copy(), sample_weight=weights)
```

The default SelectFromModel threshold is `1e-5` for MultiTaskLassoCV.
MultiTaskElasticNetCV uses the mean of the per-feature coefficient norms,
including when the selected `l1_ratio_` is `1`. This matches the pinned
reference's estimator-specific threshold rules.

Run `python tests/feature_selection/parity_linear_regression_importance.py --multi-task-lasso-cv`
and `python tests/feature_selection/parity_linear_regression_importance.py --multi-task-elastic-net-cv`
for the Float32 and Float64 comparisons.

### RidgeCV

`RidgeCVImportance[dtype](model)` supplies the coefficient accessor for dense
`RidgeCV`. Use it with SelectFromModel, RFE, or RFECV.

```mojo
from moxie.feature_selection import DenseSupervisedCV, RFECV, RidgeCVImportance, SequentialCV
from moxie.linear_model import RidgeCV

comptime Estimator = RidgeCVImportance[DType.float32]
var selector = RFECV[DenseSupervisedCV[Estimator, DType.float32]](
    Estimator(RidgeCV[DType.float32](cv=3)), cv=SequentialCV(3),
    importance_getter="coef_",
)
```

The model's `cv` selects alpha on the training rows and features available to
each fit. The selector's `cv` evaluates feature subsets. Both `"auto"` and
`"coef_"` read the fitted coefficient vector or matrix in the model's dtype.
The native Float32 model retains Float32 coefficients even in leave-one-out
mode, where scikit-learn uses Float64 coefficients. Pass the model's custom
`RidgeCVScorer` type as the adapter's second compile-time argument when using one.

After assembly, run
`python tests/feature_selection/parity_linear_regression_importance.py --ridge-cv`
for all three selectors. It covers weighted fits, single-output Float32
explicit folds and multioutput Float64 leave-one-out with per-target alphas.
Supports, rankings, CV feature counts and selected alphas are checked exactly.
Numerical comparisons use absolute and relative tolerances of `3e-4` for
Float32 and `1e-8` for Float64 to allow native and reference solver rounding.
`tests/feature_selection/test_ridge_cv_importance.mojo` exercises a typed
scorer through the public adapter in the isolated consumer assemblies.

The [diabetes gallery notebook](../../notebooks/feature_selection/plot_select_from_model_diabetes.ipynb)
shows a custom coefficient accessor for the same model and passes `RidgeCV`
directly to `DenseSupervisedCV` for sequential selection. Run
`pixi run -e notebooks notebooks notebooks/feature_selection/plot_select_from_model_diabetes.ipynb`
to reproduce that comparison.

Run `python tests/feature_selection/parity_linear_regression_importance.py --typed-coefficients`
after assembling `builds/deps` to compare single- and multioutput regression
through all three selectors to pinned scikit-learn. The harness checks supports,
rankings, and CV feature counts exactly. The absolute and relative tolerances
for coefficients, predictions, and scores are `3e-4` for Float32 and `1e-8` for
Float64 to account for native and reference least-squares solver rounding.

### Feature-importance providers

`DenseFeatureImportance[Estimator, dtype](model)` adapts supervised dense
estimators implementing [`FeatureImportancesProvider`](../interfaces.md#shared-contract).
All four dense trees work with this adapter, with their native target types and
either supported feature dtype.

```mojo
from moxie.feature_selection import DenseFeatureImportance, SelectFromModel
from moxie.tree import ExtraTreeRegressor

comptime Tree = ExtraTreeRegressor[DType.float64]
var selector = SelectFromModel(
    DenseFeatureImportance[Tree, DType.float64, allow_nan=True](Tree(random_state=0)),
)
```

Use the model's feature dtype for `dtype`. For a Float64 model with Float32
selector inputs, set `promote_float32_input=True` to widen features when
calling the model. The adapter reads an owned rank-one importance vector
through `"auto"` or `"feature_importances_"`.
`SelectFromModel` computes thresholds and ranks features in the model's
importance dtype, including Float64 importances for Float32 input. Transformed
features keep the input dtype. The adapter's `feature_importances()` accessor
returns the input dtype and `selection_importances()` returns the native
importance dtype. The fitted model is available through `selector.estimator_().model`.
Optional fit and score weights use the selector's dtype. The adapter forwards
weights of the model's dtype and widens Float32 weights for models that take
Float64 weights. Set the `allow_nan=True` type
parameter for a model configuration that supports missing inputs. The flag
controls selector transformation and the model still validates fitting inputs.
A fitted copy supports `prefit=True`.

The adapter preserves the wrapped model's typed prediction, scoring,
classifier/regressor, probability and decision capabilities. Use it with RFE
for prediction after elimination, or with `DenseSupervisedCV` for RFECV when
the model scores. RandomForest and ExtraTrees classifiers and regressors can
use the same adapter.

```mojo
from moxie.ensemble import RandomForestClassifier
from moxie.feature_selection import DenseFeatureImportance, DenseSupervisedCV, RFECV

comptime Model = RandomForestClassifier[]
comptime Adapter = DenseFeatureImportance[Model, DType.float32, allow_nan=True]
var selector = RFECV[DenseSupervisedCV[Adapter, DType.float32]](
    Adapter(Model(random_state=11)),
)
_ = selector.fit(X, y)
var predictions = selector.predict(X)
```

Probability responses use the wrapped model's native type, such as a list
of probability arrays for trees. Classifiers implementing the shared
`ClassifierClasses` trait also expose `classes_()` through the adapter and
recursive selectors. The dedicated `ForestImportance` and
`DecisionTreeClassifierImportance` adapters expose ordered class labels for
their respective models, and `DecisionTreeClassifierImportance` returns a
single probability matrix.

Classic [`GradientBoostingRegressor`](../../families/ensemble/docs/gradient-boosting-regressor.md)
and [`GradientBoostingClassifier`](../../families/ensemble/docs/gradient-boosting-classifier.md)
use the same adapter with SelectFromModel, RFE, and RFECV. Keep the default
finite-input validation. Fit and score weights use the feature dtype at the
selector boundary. The adapter widens Float32 weights and preserves Float64
importances for thresholding and ranking. SelectFromModel defaults to the mean
importance and accepts an already fitted adapter with `prefit=True`.

Regression targets and predictions are Float64 arrays in both feature dtypes.

```mojo
from moxie.ensemble import GradientBoostingRegressor
from moxie.feature_selection import DenseFeatureImportance, FeatureCount, RFE

comptime Boosting = GradientBoostingRegressor[DType.float32]
comptime Importance = DenseFeatureImportance[Boosting, DType.float32]
var selector = RFE(
    Importance(Boosting(n_estimators=20, random_state=7)),
    n_features_to_select=FeatureCount(2),
)
_ = selector.fit(X, y)
var predictions = selector.predict(X)
```

For classification, the model's label type determines the target, predictions,
and the owned result of `classes_()`. With string labels, this result is a
`StringTarget` and `.values()` returns the labels as a list. RFE and RFECV
forward `predict_proba`, `predict_log_proba`, and `decision_function` using
the selected columns. SelectFromModel exposes these methods through its fitted
adapter, which takes the original feature matrix. Integer CV uses stratified
folds for these classifier adapters.

```mojo
from moxie.ensemble import GradientBoostingClassifier
from moxie.feature_selection import DenseFeatureImportance, DenseSupervisedCV, RFECV, SequentialCV

comptime Boosting = GradientBoostingClassifier[DType.float32, string_labels=True]
comptime Importance = DenseFeatureImportance[Boosting, DType.float32]
comptime CV = DenseSupervisedCV[Importance, DType.float32]
var selector = RFECV[CV](
    Importance(Boosting(n_estimators=20, random_state=7)), cv=SequentialCV(3),
)
_ = selector.fit(X, y)  # Float32 features and a StringTarget
var probabilities = selector.predict_proba(X)
```

[`AdaBoostClassifier`](../../families/ensemble/docs/adaboost-classifier.md) and
[`AdaBoostRegressor`](../../families/ensemble/docs/adaboost-regressor.md) use the
same adapter with their default decision trees or a weak estimator that
provides Float64 feature importances. The adapter reads the ensemble's
stage-weighted importances. Keep the default finite-input validation.

```mojo
from moxie.ensemble import AdaBoostClassifier
from moxie.feature_selection import DenseFeatureImportance, SelectFromModel

comptime Boosting = AdaBoostClassifier[DType.float32, label_dtype=DType.int64]
comptime Importance = DenseFeatureImportance[Boosting, DType.float32]
var selector = SelectFromModel(Importance(Boosting(n_estimators=20, random_state=11)))
_ = selector.fit(X, y)  # Float32 features and Int64 labels
var selected = selector.transform(X)
```

AdaBoost regression uses Float64 targets and predictions. AdaBoost
classification preserves the configured target type and class order, and
recursive selectors forward probabilities, log probabilities, and decisions.
When the wrapped classifier implements `NumericClassifierClasses`,
`DenseFeatureImportance`, RFE, and RFECV expose its `ClassLabelDType` and
ordered `get_classes()` through that same trait.
If Mojo 1.0.0 fails to infer the type in a trait-constrained call, bind
`RFE[Importance]` to a `comptime` alias, assert its conformance with
`conforms_to`, and pass the alias as the explicit type argument.

`DecisionTreeClassifierImportance` supports single-output classification.
Its `feature_importances()` returns the selector's declared dtype.
`selection_importances()` returns the owned Float64 vector used by
`SelectFromModel` for thresholds and top-k ranking and by recursive selectors
for elimination.
With this adapter, fit accepts dense NaN features and transform preserves NaNs
in the selected columns, in input feature order.
For a Float64 tree, use
`DecisionTreeClassifierImportance[model_feature_dtype=DType.float64](model)`.
This passes Float64 features to the tree so it can encode categories before
narrowing numerical features. Existing adapters around Float32 trees convert
Float64 input before fitting or prediction.

```mojo
from moxie.feature_selection import LinearRegressionImportance, SelectFromModel
from moxie.linear_model import LinearRegression

var selector = SelectFromModel(LinearRegressionImportance(LinearRegression()))
_ = selector.fit(X, y)
var selected = selector.transform(X)
```

The explicit `LinearRegressionImportance(model)` adapter lets the same dense
regressor work with `SelectFromModel`, `RFE`, and
`RFECV[DenseSupervisedCV[Estimator, dtype]]`, where `Estimator` is
`LinearRegressionImportance[dtype]`. Use same-dtype Float32 or Float64 arrays
for `X`, `y`, and optional sample weights. Vector targets keep vector
coefficients and predictions. For matrix targets, coefficients have shape
`(n_outputs, n_features)` and predictions retain the target's output axis.

`BayesianRidgeImportance(BayesianRidge())` works with the same three selectors.
Use a single target with shape `(n_samples,)` or `(n_samples, 1)` and optional
sample weights with shape `(n_samples,)`. Use one dtype, Float32 or Float64,
for features, targets and weights. The adapter exposes borrowed fluent fit and
typed parameter records. With RFE and RFECV, `predict(X)` returns the posterior
mean. For predictive standard deviations, call
`selector.estimator_().model.predict_std(selector.transform(X))`.

`ForestImportance(model)` adapts the dense RandomForest and ExtraTrees
estimators to `SelectFromModel`, `RFE`, and
`RFECV[DenseSupervisedCV[Estimator, Estimator.dtype]]`, where `Estimator` is the
adapter type. Classifiers use the forest's single-output configuration and
keep its typed labels and probability column order. The adapter uses the
forest's feature dtype, which defaults to Float32. All four public forests
can select Float64 at compile time with `feature_dtype=DType.float64`. Optional
weights use the selector's feature dtype and are widened to Float64 for the
forest. The adapter's `feature_importances()` returns the feature dtype.
All three selectors read the owned Float64 vector through
`selection_importances()` with `"auto"` or `"feature_importances_"`.
The adapter preserves fitted state when copied for `prefit=True` and starts
unfitted when cloned.

The focused tree-ensemble parity driver checks selection, predictions, class
order, weighted fitting and three-fold RFECV with the source-built oracle. From the
assembled root, run `python families/ensemble/tools/prepare_oracle.py`, then
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/feature_selection/parity_forest_importance.py --build-only`
with the locked Mojo on PATH. Compare the outputs with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 families/ensemble/builds/oracle-env/bin/python tests/feature_selection/parity_forest_importance.py --compare-only`.
Pass `--generic-only` to both runs to check `DenseFeatureImportance` with a
decision-tree regressor, forests, gradient boosting, and AdaBoost. Pass
`--gradient-boosting-only` for the gradient boosting compositions or
`--gradient-boosting-classifier-only` for the six classifier compositions.
They cover both feature dtypes, strided fit and score weights, prefit and
fitted-copy ownership, and three-fold RFECV with two workers. Classifier
checks also cover binary string labels and multiclass Int64 labels, ordered
classes, probabilities, and decision scores.
Boosting comparisons use absolute and relative tolerance `1e-12` for
Float64 reduction-order rounding. Masks, ranks, shapes, and labels are exact.
Forest comparisons use relative tolerance `2e-6` and absolute tolerance
`2e-7` for reductions and the Float32 importance conversion.

Pass `--adaboost-only` to both runs for the three selectors with a Float32
AdaBoost classifier with Int64 labels and a Float64 AdaBoost regressor. The
comparisons use the same Float64 tolerances as gradient boosting and check
supports, learned class order, and RFECV fold outputs.

A data-dependent limit implements `FeatureLimitPolicy.resolve[dtype](X)` and is
passed as `max_features=YourPolicy()`. It is evaluated during fit and stored as
`max_features_()`. Before fit, a callable policy raises, including in prefit mode.
Its type needs a default constructor and independently copied configuration. See `HalfFeatures` in
`tests/feature_selection/test_from_model.mojo` for an example. The policy type is fixed at compile
time; replacing it with a different type requires a new selector.

## Incremental fitting

`partial_fit(X, y=None)` is available only when the adapter implements
`IncrementalSelectionEstimator`. Lasso and ElasticNet lack this capability, so
calling it on their selectors fails at compile time. The first call clones the
constructor configuration; later calls update the learned model. An ordinary
`fit` resets it, and `partial_fit` after `fit` continues that fitted state.
Support and thresholds are recomputed from the current importances when queried.

```mojo
from moxie.decomposition import IncrementalPCA
from moxie.feature_selection import IncrementalPCAImportance, IncrementalPCAUpdateParams

var selector = SelectFromModel(
    IncrementalPCAImportance(IncrementalPCA[DType.float64](1)),
    importance_getter="components_",
)
selector.partial_fit(first_batch)
selector.partial_fit(next_batch, partial_fit_params=IncrementalPCAUpdateParams())
var selected = selector.transform(X)
```

This adapter selects original columns using PCA loading norms; it does not return
PCA projections. `importance_getter="components_"` is required, as it is with
sklearn's IncrementalPCA. See `examples/feature_selection/from_model_incremental.mojo` for a
complete example. The underlying decomposition implementation is a verified,
live external dependency; this family supplies only its adapter.

An incremental adapter defines a copyable `PartialFitParams` record and
`partial_fit_selection(X, y, params: Optional[Self.PartialFitParams])`. The
selector forwards its `partial_fit_params` record on every batch. This permits
adapter-specific classes or sample weights without requiring them from all
models. `IncrementalPCAUpdateParams` contains `check_input=True`; PCA does not
accept sample weights. Native PCA always checks shape and finiteness even when
`check_input=False`. Use its default `copy=True`: the selector does not expose
PCA's separate input-mutating methods required for `copy=False`.

A callable feature limit is evaluated once on the first partial fit, or on each
ordinary fit. With `prefit=True`, the first partial fit copies the already fitted
model; later calls do nothing. This branch ignores feature names, matching the
reference. Otherwise `partial_fit_named(X, y, names, partial_fit_params=...)`
records names on the first call and checks their order on later named batches.
Unnamed later batches preserve existing names; names provided only on a later
batch do not create learned names. Python name warnings are not emitted.

Native updates operate on an owned copy and commit only after success, preserving
previous learned state on failure. Consequently Python estimator object identity
is not preserved; `estimator_()` returns an independent snapshot. Cumulative
updates follow sklearn's default, metadata-routing-disabled path. They do not
reproduce the pinned reference's routing-enabled branch that reclones on every
batch. General Python metadata routing remains unavailable.

## Configurable output

`SelectFromModel` supports `set_output(transform="table")` with Float32 and
Float64 features. Call `fit_transform_output(X, y)` or `transform_output(X)`
and access the `ColumnTable[dtype]` arm of the result. The table owns its data
and preserves the row count even when no columns are selected.
`set_output(transform="default")` selects the array arm. Calling `set_output()`
preserves the mode, and clones carry it into their next fit.

Fit with a numeric `ColumnTable` to retain its feature names. The table
`fit` overload forwards `sample_weight` to compatible adapters. Transforming a
table after a named fit checks that the names match in order. Fits on arrays
generate names such as `x0` and `x2` from the original column positions.
Use `fit_transform_table` and `transform_table` for a statically typed table,
or the regular array methods in array-only compositions. A transformer-only
`Pipeline` can configure this output when `SelectFromModel` is its final step.

Other estimator adapters, arbitrary fit-parameter routing, Python bindings/tags
and warning transport remain gaps. Sparse inputs and importances
remain deferred. The adopted Lasso/ElasticNet restrictions (cyclic fitting, no
Gram precomputation, no multitask group penalty or CV) remain in force.

## Validation

Run `python tests/feature_selection/parity_from_model_output.py` after
assembling `builds/deps`, with the pinned scikit-learn build and pandas on
the Python path. It compares output containers, column names, row counts,
and exact selected values in Float32 and Float64. It also exercises the
native Pipeline, clone, and named-input contracts.

`pixi run build` and `pixi run test` compile all family modules, the example and
two isolated consumers. Tests exercise real Lasso/ElasticNet fitting, multiple
outputs, weights, clone/refit/prefit ownership, threshold updates, names, invalid
inputs, empty selections and callable limits in both dtypes.

`pixi run parity` includes `tests/feature_selection/parity_from_model.py`. It executes threshold,
importance-aggregation and mask bodies from the recorded local sklearn revision,
including positive/negative strides, ties, zero coefficients and nonfinite
importances. Real native Lasso/ElasticNet wrapper cases use orthogonal designs
whose analytic solutions validate fit/weight routing independently of the wrapper.
Masks and transformed values compare exactly. Numerical tolerances are
Float32 rtol `3e-5`/atol `2e-8` and Float64 rtol `3e-8`/atol `2e-12`
for bounded fixtures, accommodating reduction order and generic-power differences; they do not certify ill-conditioned models or extreme norms.
This is not sklearn's complete estimator validation or metadata-routing pipeline.
No performance claim is made.

`tests/feature_selection/test_from_model_incremental.mojo` covers cumulative state, clone/reset,
prefit snapshots, names, failed-update rollback and first-call feature limits.
The incremental example and both isolated consumers use real IncrementalPCA.
`tests/feature_selection/parity_from_model_incremental.py` executes the actual pinned sklearn
SelectFromModel and IncrementalPCA across 24 cases / 72 batches, including
prefit, partial fit after ordinary fit, two component counts, both dtypes and
negative strides. Masks, row counts and transformed values compare exactly;
loading magnitudes, thresholds and running moments use Float32 rtol `2e-4` /
atol `2e-5` and Float64 rtol `3e-8` / atol `3e-9`. These bounded, separated-spectrum
fixtures accommodate native SVD/reduction order and retained Float32 factors;
they do not certify degenerate bases or extreme conditioning.

`DecisionTreeClassifierImportance` adds a production classifier adapter for
dense Float32/Float64 features and native string/Int64 targets. See
[classifier selection](classifier-selection.md) for the supported single-output
contract, dependency provenance and parity checks.

The [focused tree and forest selector comparison](../tree/estimators.md) checks
generic-adapter masks and transformed values against pinned scikit-learn.
