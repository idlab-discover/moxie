# Public API status

The family exports SVC, NuSVC, SVR, NuSVR, OneClassSVM, LinearSVC, LinearSVR
and l1_min_c as native implementations. It also exports their typed parameter
records and capability traits. The [kernel API](../algorithms/c_svm/docs/api.md)
and [linear API](../algorithms/linear/docs/api.md) describe signatures, supported
settings, learned arrays and native adaptations.

Fit and parameter setters return a mutable borrow. Cloning copies constructor
configuration into an unfitted estimator. Kernel `coef_()` is a computed method;
native callable kernels use a `KernelProvider` passed explicitly during fitting
and inference. The [linear schemas](../algorithms/linear/docs/api.md#native-model-files)
and [kernel schemas](../algorithms/c_svm/docs/api.md#native-model-files) support
experimental native model files.
See [scope.md](scope.md) for exclusions and edge limitations.

## Multiclass composition

Wrap a numeric-label SVC or NuSVC in the multiclass family's
[`BinaryAdapter`](../../../docs/multiclass/family.md#binary-adapter-for-numeric-list-labels)
to use it in `OneVsRestClassifier` or `OneVsOneClassifier`.

```mojo
from moxie.multiclass import BinaryAdapter, OneVsOneClassifier
from moxie.svm import SVC

var model = OneVsOneClassifier(BinaryAdapter(SVC(kernel="linear")))
_ = model.fit(X, y)
```

`X` is a Float64 matrix and `y` is an Int64 vector with the default wrapper
parameters. The adapter translates each binary target to the estimator's native
List labels. With `kernel="precomputed"`, OvO selects a square submatrix for each
class pair during fit. Prediction takes one column per original training sample
in training order.

`SVC.copy()` and `NuSVC.copy()` copy fitted state, including the engine buffers
and any retained training snapshot. `clone(model)` copies constructor settings
into an unfitted estimator. The SVC example compares OvR and OvO class order
and predictions exactly and Float64 decision values within the family solver
tolerance against scikit-learn. [Tie-breaking notebook](../../../notebooks/svm/plot_svm_tie_breaking.ipynb)

`tests/test_nu_svc_multiclass.mojo` exercises fitted copy independence, clone,
and the runtime pairwise capability. After building it with the locked Mojo
toolchain, run `python families/svm/tests/nu_svc_multiclass_parity.py` with the
pinned scikit-learn build on the Python import path. It checks sorted classes
and predictions exactly for linear OvR and OvO, and also checks the training
indices and rectangular query predictions for precomputed OvO.

## LinearSVC composition

Calibration accepts `CalibratedClassifierCV(adapt_classifier(LinearSVC()))`
with a Float64 vector of integer-valued labels. For coefficient-based
selection, use `SelectFromModel(LinearSVCImportance(LinearSVC()))` with the
classifier's native `List[Float64]` target. In a univariate selection pipeline,
configure the scorer to accept that same label list.

```mojo
from moxie.feature_selection import BuiltinScorer, SelectKBest
from moxie.pipeline import make_pipeline
from moxie.svm import LinearSVC

comptime Scorer = BuiltinScorer[DType.float64, DType.float64, List[Float64]]
var model = make_pipeline(SelectKBest(Scorer("f_classif"), k=2), LinearSVC())
_ = model.fit(X, y)
```

The focused `test_linear_composition.mojo` contract runs with the SVM native
tests. Its pinned sklearn comparison checks class order, predictions, selected
features, and transformed values exactly. It allows `rtol=2e-6` and
`atol=2e-7` for margins and sigmoid probabilities because solvers can stop on
different iterations. From the repository root, after building the contract
binary with locked Mojo 1.0.0, run the comparison with scikit-learn built from
revision `4358542a1bd39af2e7e1cbace8b9fed067473c5b` on the Python import path.

```shell
python - <<'PY'
from families.svm.tools.check import ROOT, assemble, compile_file

assemble(ROOT)
source = ROOT / "tests/test_linear_composition.mojo"
compile_file(source, ROOT / "builds" / source.stem)
PY
python families/svm/tests/linear_composition_parity.py
```

## Class labels

`SVC`, `NuSVC`, and `LinearSVC` provide `ClassifierClasses` for every
supported label type. Their `get_classes()` method returns an owned copy of
the fitted `classes_` list and raises a NotFittedError-style error before fit.
For example, a pipeline ending in `LinearSVC[String]` exposes the ordered
strings through `pipe.classes_()`.

`make_numeric_calibrator` accepts `SVC`, `NuSVC`, and `LinearSVC`
specialized with `Int32`, `UInt64`, or `Scalar[DType.bool]`. Pass a native List to
`fit` and `score`. The calibrator preserves the List element type in
`get_classes()` and `predict()`, and returns Float64 probabilities in class
order. It uses consecutive class codes internally, so adjacent UInt64 labels
above the Int64 range stay distinct.

```mojo
from moxie.calibration import make_numeric_calibrator
from moxie.svm import LinearSVC

var calibrated = make_numeric_calibrator(
    LinearSVC[Scalar[DType.bool]](dual=False, random_state=0), cv=3,
)
_ = calibrated.fit(X, boolean_labels)  # List[Scalar[DType.bool]]
```

Build `tests/test_typed_calibration.mojo` using the commands above and run
`python families/svm/tests/typed_calibration_parity.py`. The test checks
unfitted and fitted [native archive round trips](../../../docs/calibration/family.md#native-model-files).
After loading, classes and predictions match scikit-learn exactly. The
frozen LinearSVC case checks its fitted archive, outer CV split codes and
rejection of wide labels by the Float64 adapter. The test allows `1e-15` for weighted accuracy and uses `rtol=2e-6` and `atol=2e-7` for
sigmoid probabilities to account for solver stopping differences.

All three classifiers expose `NumericClassifierClasses` with `Float64`,
`Float32`, `Int32`, `Int64`, `Int`, `UInt64` and `Scalar[DType.bool]` labels.
`FixedThresholdClassifier` accepts native List targets with Float64, Float32,
Int32, Int64, Int or scalar Boolean labels and predicts the same label type.
Use Int64 to select the positive class for an Int label.

Direct `fit(X, y)` and `score(X, y, sample_weight=...)` on `SVC`, `NuSVC`,
and `LinearSVC` accept a rank-one numeric or Boolean `NDArray` target with
one element per row of Float32 or Float64 `X`. The default Float64 label type
converts numeric array elements to Float64 and raises `ValueError` if an
integer would change value during conversion. To preserve such labels, use
a typed estimator such as `SVC[Int64]()` with an `NDArray[DType.int64]`
target. Signed integers, unsigned integers, and Float32 labels accept arrays
of their matching dtype. Native `Int` labels accept Int64 arrays.
Both `Bool` and `Scalar[DType.bool]` accept `NDArray[DType.bool]` targets
and preserve their declared label type in classes and predictions. Use
`Scalar[DType.bool]` if the same estimator will be used with threshold wrappers.
Array targets are read in logical order, including strided views.
Reshape single-column target matrices before calling these overloads.
Predictions and the composition target type are typed Lists. String labels
use `List[String]`.

The same array target works with `feature_names=` on a dense matrix or
with a numeric `ColumnTable`. Table calls learn and check names in schema
order. For example, `LinearSVC().fit(table, y).score(table, y)` accepts a
rank-one numeric array `y`. Both forms accept optional Float64 sample weights
for fit and score.

`tests/test_classifier_array_targets.mojo` checks the native contract.
`tests/classifier_array_targets_parity.py` compares its plain and weighted
scores with the pinned scikit-learn build, including DataFrame equivalents
of the explicitly named arrays and numeric tables.

Build `test_typed_array_targets.mojo` using the same commands as the
LinearSVC composition test, then run
`python families/svm/tests/typed_array_targets_parity.py` with the pinned
scikit-learn build on the Python import path. It uses the adjacent Int64
labels `2**53` and `2**53 + 1` for array, named, table, and callable fits.
It also checks adjacent UInt64 labels above Int64's range, Boolean labels in
a named table fit, and signed Int16 labels after saving and loading fitted
models with their typed schemas. For all three classifiers it also checks
reverse-strided Boolean arrays and fitted model files with scalar Boolean
labels. Classes and predictions compare exactly.
Weighted accuracy allows `atol=1e-15` for Float64 division.
The LinearSVC test also fits and scores a Float32 feature view with reversed
rows and stepped columns using `List[UInt64]` labels. It compares margins
with `rtol=2e-6` and `atol=2e-7` for solver stopping and rounding differences.

```mojo
from moxie.model_selection import FixedThresholdClassifier
from moxie.svm import SVC

var model = FixedThresholdClassifier(
    SVC(kernel="linear"), threshold=0.6,
    pos_label=Float64(-3), response_method="decision_function",
)
var prediction = model.fit(X, y).predict(X_query)
```

Here `y` is a `List[Float64]` containing the two labels `-3` and `7`.
For SVC and NuSVC, automatic threshold response selection follows the
`probability` setting. It uses decision scores by default and probabilities
with `probability=True`. SVM consumers can query the same setting through
`ProbabilisticSVC.has_predict_proba()`, inherited from `ProbabilityAvailability`.

`SVC[Int32]`, `NuSVC[Int32]`, and `LinearSVC[Int32]` accept
`List[Int32]` in fixed and tuned threshold classifiers. Fitted classes and
predictions retain that type. Pass an explicit positive label as
`rebind[Scalar[Model.ClassLabelDType]](Int32(label))`, where `Model` is the
concrete SVM type. This gives the locked Mojo compiler the associated type
expected by the constructor.

Specialize `SVC`, `NuSVC`, or `LinearSVC` with `Scalar[DType.bool]` to
use Boolean labels with either threshold wrapper. The wrappers take and return
`List[Scalar[DType.bool]]`. To choose `False` as the positive class, bind it
to a scalar of that type and use the same
`rebind[Scalar[Model.ClassLabelDType]](label)` pattern.

From the repository root, build `families/svm/tests/test_kernel_threshold.mojo`
using the same commands as the LinearSVC composition test, then run
`python families/svm/tests/kernel_threshold_parity.py` with the pinned
scikit-learn build on the Python import path. The comparison checks class
order, thresholded predictions, and weighted accuracy for both response paths,
as well as fitted feature counts for all three classifiers. The Int32 cases
use adjacent large negative labels and compare exact class order and
predictions, plus the selected cutoff and best score for tuned LinearSVC.
The Boolean cases check the class and prediction dtype, the selected cutoff
and the full tuning curves. Curve scores allow an absolute difference of
`2e-12` for differences in native reduction and interpolation.

## Named regression targets

SVR, NuSVR, and LinearSVR accept rank-one numeric array targets on both
`fit` and `score` with explicitly named arrays or a numeric `ColumnTable`.
Use `LinearSVR().fit(table, y).score(table, y)` to reuse a Float32 or Int64
target on both calls. Targets convert to Float64 in logical array order.
The native API requires one value per row. Pass optional Float64 sample
weights to either call.

Build `test_regressor_named_targets.mojo` using the same commands as the
LinearSVC composition test, then run
`python families/svm/tests/regressor_named_targets_parity.py` with the pinned
scikit-learn build on the Python import path. It compares predictions and R²
with `rtol=2e-7` and `atol=2e-8` for solver stopping and reduction order.

## Fitted kernel regressor copies

`SVR.copy()` and `NuSVR.copy()` preserve configuration, metadata requests,
learned attributes and prediction state in independent storage. This includes
the training snapshot used by native callable kernels. Continue to supply the
kernel provider when predicting with a callable fit. Use `clone(model)` to
copy configuration and metadata requests into an unfitted estimator.

Build `test_kernel_regressor_copy.mojo` using the same commands as the
LinearSVC composition test, then run
`python families/svm/tests/kernel_regressor_copy_parity.py` with pinned
scikit-learn on the Python import path. The comparison uses Python's
`deepcopy` and checks predictions and linear coefficients after refitting
the source model. It allows `rtol=2e-7` and `atol=2e-8` for solver arithmetic
and stopping differences. The prefit SVR test wraps the model in
`DenseFeatureImportance` with a typed `coef_()` accessor and matches
`SelectFromModel`'s transformed columns exactly.

## Fitted input width

All seven estimators implement the shared `InputFeatureCount` trait.
Use `get_n_features_in()` to read the fitted `n_features_in_` through a
generic consumer such as `FrozenEstimator` or a classifier threshold
wrapper. The accessor raises `AttributeError` before fit, including on an
ordinary estimator clone. A successful refit replaces the reported width.
For a precomputed kernel, the width is the number of columns in the training
Gram matrix. Native callable kernels report the width of the training
features passed to the provider. sklearn's Python callable path skips recording
that attribute.

Build `test_fitted_feature_count.mojo` using the same commands as the LinearSVC
composition test, then run `python families/svm/tests/fitted_feature_count_parity.py`
with the pinned scikit-learn build on the Python import path. The comparison
checks exact widths for the three regressors and OneClassSVM, including
precomputed SVR and forwarding through FrozenEstimator. It also checks the
documented callable-kernel difference.

## SVC cross-validation and grid search

`cross_validate`, `cross_val_score`, and `GridSearchCV` accept
`make_pipeline(StandardScaler(), SVC())`. Each fold clones both steps and
fits the scaler on that fold's training rows. The
[SVC search example](../examples/model_selection_adapter.mojo) uses
`DenseSupervisedAdapter` with `List[Float64]` labels. The family callbacks map
`C` and `gamma` for bare SVC or `svc__C` and `svc__gamma` for the default
named pipeline into the typed parameter record. Both examples use five
unshuffled stratified folds when search omits `cv`. The pipeline adapter
selects classification explicitly with `classifier=True`. Pass materialized
`IndexSplit` folds at construction or a native splitter to `fit`. With
`StratifiedShuffleSplit`, pass the Int64 class vector as `split_target`
alongside SVC's `List[Float64]` fit target.

Supply separate Float64 vectors for fit and score weights through
`fit_metadata=` and `score_metadata=` in cross-validation, or as the two
metadata arguments to `GridSearchCV.fit`. The adapter selects training
weights for SVC and test weights for the scorer. StandardScaler fits on the
training rows without weights. The final refit uses the full fit-weight
vector. Transfer each vector with `^` or copy it to keep it for another call.

Use `scaled_svc_search_adapter("accuracy")` to create a
`NamedScaledSVCSearch` adapter with accuracy as its default scorer.
`GridSearchCV[NamedScaledSVCSearch]`, `cross_validate[NamedScaledSVCSearch]`,
and `cross_val_score[NamedScaledSVCSearch]` accept `scoring="balanced_accuracy"`
to override that default. An unknown name raises before fitting.
Transfer an explicit fold list with `cv=folds^` or pass a splitter.

`cross_validate` returns a typed result with score arrays of shape
`(1, n_splits, n_metrics)`. Passing a single name as a string labels the
metric column `"score"`. Pass `scoring=["balanced_accuracy", "accuracy"]`
to score each fitted fold with both metrics. The list supplies the labels
and order of the metric columns.
With `return_train_score=True`, the training scores use the training rows of
the score-weight vector. Set `return_estimator=True` and
`return_indices=True` to retrieve the fitted pipelines and their ordered
train/test splits.

The [RBF parameters notebook](../../../notebooks/svm/plot_rbf_parameters.ipynb)
compares these compositions with pinned scikit-learn, including the exact
train and test index order from seeded `StratifiedShuffleSplit`, candidate
order, per-fold scores, ranks, best parameters, and refit predictions.
The weighted multi-metric comparison checks the default stratified folds,
the ordered train and test scores, and held-out predictions from the fitted
pipelines. Both cross-validation and grid search use separate fit and score
weights.

For binary ROC AUC, pass `scoring="roc_auc"` directly to cross-validation
or to the grid-search constructor.
The registered scorer uses the pipeline's `decision_function` and accepts
optional score weights. SVC returns one margin per sample, with larger values
favoring the larger class label. For multiclass targets, select a multiclass
name such as `roc_auc_ovr`. The notebook checks weighted binary fold scores,
candidate ranks, refit predictions, and the weighted refit score against
scikit-learn.

Use `average_precision` the same way with the binary pipeline and its fit and
score weights. The scorer treats numeric label `1` as positive.
For fitted classes `[1, 2]`, it negates the pipeline's decision
margins before computing average precision. The notebook checks the default
cross-validation folds, grid-search results, and weighted refit score against
scikit-learn with SVC probability estimation disabled.

For multiclass macro one-vs-rest ROC AUC, use the name `roc_auc_ovr` and
configure `SVC(probability=True, random_state=42)`. The registered scorer
uses the pipeline's `predict_proba` with one column per fitted class in
sorted order. It passes held-out sample weights to each one-vs-rest AUC
and averages the class AUCs equally. Each scored fold must contain every
fitted class. The notebook compares this scorer with scikit-learn's
`roc_auc_ovr` for cross-validation and grid search and checks the refitted
class order and probabilities.

For named probability scoring, enable SVC probabilities and pass the ordered
list `["balanced_accuracy", "neg_log_loss", "d2_log_loss_score", "roc_auc_ovr_weighted"]`
as `scoring=` to `GridSearchCV[NamedScaledSVCSearch]`. The names label the
metric columns in order. Set `refit="neg_log_loss"` to select the candidate with
the lowest mean log loss. To score the refitted search with weights, call
`search.score(X, y, metadata=Optional[Dense](weights.copy()))`. The named
probability scorers infer labels from the scored targets, so include every
fitted class in each scored fold. A pipeline fitted with probability disabled
raises when a probability scorer calls `predict_proba`.

The RBF notebook compares all four named scores on every weighted test fold
and checks score summaries, ranks, refit selection, and the weighted score
after refitting against pinned scikit-learn. The weighted OvR scorer averages
the class AUCs by each class's total held-out weight. Both OvR rank checks
allow ties between means within `2e-15` to account for Float64 rounding.

For a precomputed kernel, use `PrecomputedSVCSearch()` from the same example
module with `SVC(kernel="precomputed")`. Pass the square training Gram matrix
to CV or search. The adapter selects training columns in fold index order
for both the square training blocks and the rectangular test blocks. Labels
and weights are selected by row. Refitting uses the full Gram matrix and fit
weights, and subsequent queries need one column per original training sample.
The adapter's explicit type selects pairwise slicing in Mojo. It supports the
same default stratified folds, estimator scoring, and `C` and `gamma`
candidate keys as the ordinary SVC adapter. As in sklearn, `gamma` does not
affect a precomputed kernel.

Build `test_svc_pairwise_search.mojo` with the locked toolchain and the same
include paths as `test_linear_composition.mojo`, then run
`python families/svm/tests/svc_pairwise_search_parity.py` with pinned
scikit-learn on the Python import path. The comparison uses nonascending
training indices and separate fit and score weights. Weighted scores allow
`atol=1e-15` for floating-point arithmetic. Candidate ranks, selected
parameters, and refit labels compare exactly. Refit margins allow
`rtol=2e-6` and `atol=2e-7` for solver stopping and reduction order.

## LinearSVC validation curves

The [regularization scaling notebook](../../../notebooks/svm/plot_svm_scale_c.ipynb)
uses `DenseSupervisedAdapter[LinearSVC[Int], List[Int]]` and a callback that
assigns each candidate to the estimator's `C` parameter. Pass `ShuffleSplit`
directly as `cv` to `validation_curve`. It splits by sample count, so the
estimator's integer label list needs no `split_target` conversion. The call
returns train and test accuracy arrays with axes for candidates and folds.

The notebook runs the pinned gallery's L1 and L2 sweeps at three training
fractions. It seeds LinearSVC explicitly and checks fold indices and all
train and test accuracies against pinned scikit-learn.

## Routed fit weights in multioutput models

`MultiOutputClassifier` and `MultiOutputRegressor` use the generic SVM fit
request to resolve weights before fitting each cloned child. Pass a typed
`metadata=` map keyed by the configured request name.

```mojo
from numojo import NDArray
from moxie.multioutput import MultiOutputClassifier
from moxie.svm import SVC

var child = SVC[Int]()
_ = child.set_fit_request(sample_weight="training_weight")
var model = MultiOutputClassifier(child^)
var metadata = Dict[String, NDArray[DType.float64]]()
metadata["training_weight"] = weights.copy()
_ = model.fit(X, y, metadata=metadata)
```

Here `X` is a Float64 matrix, `y` is an Int64 matrix with one column per
output, and `weights` is a Float64 vector with one value per row. The same
metadata keyword works for `MultiOutputRegressor` with Float64 targets.
Score requests are available to parents that route score metadata.

From the repository root, after building `test_metadata_composition.mojo` with
the locked toolchain, run `python families/svm/tests/metadata_composition_parity.py`
with the pinned scikit-learn build on the Python import path. The six supervised
estimators are checked on two outputs each. Class predictions compare exactly.
Regression uses `rtol=2e-6` and `atol=2e-7` for solver termination and
Float64 reduction differences.

## Compile and validate

Run `pixi run build`, `pixi run test` and `pixi run parity` from the family root.
Explicit manifests compose the family, engines and algorithms into one verified
namespace. Two isolated consumers compile and execute real estimators against
live Moxie sources. Parity checks compare numerical results with the pinned local
scikit-learn source; compilation alone does not establish parity.
