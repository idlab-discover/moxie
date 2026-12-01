# Dense RidgeCV

Import `RidgeCV` and `RidgeCVParams` from `moxie.linear_model`.
The estimator takes Float32 or Float64 `NDArray` features `(samples, features)`
and same-dtype targets `(samples,)` or `(samples, targets)`. Both array and
scalar sample weights are supported through keyword `sample_weight=`.
Features, targets and weights can be strided. The fit leaves all input
storage untouched.

```mojo
var candidates: List[Float64] = [0.01, 0.1, 1.0]
var ridge = RidgeCV[DType.float64](
    alphas=candidates^, alpha_per_target=True, store_cv_results=True,
)
var predictions = ridge.fit(X, y, sample_weight=weights).predict(X)
```

The default candidates are `[0.1, 1.0, 10.0]`. A single Float64 or a
`List[Float64]` is accepted. Leave-one-out candidates must be finite and positive.
Leave-one-out selection (`cv=None`, `scoring=None`) maximizes negative mean squared
leave-one-out error in the weighted design. The first candidate wins exact
ties. Differences in reduction order can change the winner when candidates'
errors differ only by roundoff, as with some weighted constant targets.
`gcv_mode=None`, `"auto"` and `"eigen"` factor the sample Gram matrix when
samples are no more numerous than features and the feature covariance
otherwise. Explicit `"svd"` factors the design matrix. The intercept is
unpenalized and enabled by default. X and y are centered and rescaled in
Float64 in either input dtype. After selection, the shared Ridge SVD solver
fits the selected penalty on the full prepared data in Float64.

For named or callable leave-one-out scoring, the estimator reconstructs one held-out
prediction per row and scores the full set of predictions once per alpha.
Use any registered regression scorer. With `alpha_per_target=True`, each
target is scored independently. Scorer input restrictions still apply.
For example, maximum error requires a single output per score and raises
if sample weights are supplied. When weights are provided, prediction
reconstruction divides by their square roots. A zero weight produces a
nonfinite prediction. Named regression scorers reject these predictions,
matching the pinned reference. Scalar weights expand to a vector for scoring,
including leave-one-out.
The pinned Python regression scorers that accept weights expect array-like weights.

Pass `cv=5` for unshuffled `KFold`, `cv=LinearCV(KFold(...))` for a configured
splitter, or `cv=LinearCV(splits)` for a `List[IndexSplit]`. Use
`LinearCV.from_cursor(splitter.split(...))` to capture another native splitter's
folds. The typed parameter record holds `Optional[LinearCV]` and accepts
`LinearCV(5)` for a count. Import `LinearCV` from `moxie.linear_model`.

Explicit folds use `GridSearchCV` to select the first alpha with the highest
mean held-out score, then refit dense `Ridge` on all rows in the feature dtype.
They accept finite nonnegative alphas and default to R². `scoring=` accepts the
named regression scorers in `moxie.metrics.get_scorer_names()`, including
`"r2"` and `"neg_mean_squared_error"`. Array weights are sliced for fold fitting
and for scorers that accept weights.
`store_cv_results=True` and `alpha_per_target=True` each raise with explicit folds.

### Callable scoring

Implement the public `RidgeCVScorer` trait on a copyable Mojo struct and
pass it as `scorer=` to `RidgeCV[dtype, MyScorer]`. The constructor uses
`scoring=` for a registered name. Fit rejects supplying both options.
The callable is part of the copied configuration. Set `params.scorer = None`
and apply the parameter record to clear it.

```mojo
from moxie.base import Predictor
from moxie.linear_model import RidgeCV, RidgeCVScorer
from numojo import NDArray

@fieldwise_init
struct FirstPrediction(RidgeCVScorer, Copyable):
    var multiplier: Float64

    def score[dtype: DType, E: Predictor](
        self, estimator: E, X: E.Input, y: NDArray[dtype],
        sample_weight: Optional[NDArray[dtype]],
    ) raises -> Float64:
        comptime assert E.Prediction == NDArray[dtype]
        var prediction = rebind_var[NDArray[dtype]](estimator.predict(X))
        return self.multiplier * Float64(prediction.unsafe_get(0))

var model = RidgeCV[DType.float64, FirstPrediction](cv=4, scorer=FirstPrediction(1))
```

The callable receives a fitted Ridge and held-out features in explicit-fold
mode. In leave-one-out mode, the predictor returns the precomputed held-out
predictions passed in as `X`, matching the identity predictor in scikit-learn.
Leave-one-out scoring uses Float64 predictions, targets and weights. Explicit
folds use the estimator dtype and pass the corresponding validation weights.
Each callable returns one score to maximize. With per-target selection,
leave-one-out invokes the callable for each target vector, including for a
single-column matrix. A rank-one target is scored directly. Public
`RidgeCV.score()` continues to compute R².

`alpha_` and `best_score_` are Float64 values held in the same typed union
used by Ridge for alpha configuration. With `alpha_per_target=True` and more
than one target they each hold a `List[Float64]` in target order. `coef_`,
`intercept_` and predictions have the feature dtype. One-target coefficients
and predictions are vectors, including for a column target. The intercept
is a vector, including a length-one vector for a single target and zeros
with `fit_intercept=False`. `n_features_in_` records the fitted column count.
Public `score()` computes uniform-average R², with optional sample weights.

`cv_results_` is an `Optional[NDArray[dtype]]`. With `store_cv_results=True`,
it holds squared leave-one-out residuals for `scoring=None` and held-out
predictions in the original target scale for named or callable scoring. Its shape is
`(samples, alphas)` for a vector target and `(samples, targets, alphas)`
for a matrix target. Fit replaces the fitted model on success. An error
during fit leaves the previous fitted state available. The typed parameter
record supports keyword updates and can reset optional configuration to
`None`. Clone copies configuration into an unfitted estimator.

## RidgeClassifierCV

```mojo
from moxie.linear_model import ClassWeight, RidgeClassifierCV

var model = RidgeClassifierCV[DType.float32](
    class_weight=ClassWeight.balanced_weights(), store_cv_results=True,
)
var predicted = model.fit(X, labels, sample_weight=weights).predict(X)
```

The default leave-one-out fit selects the first alpha with the highest negative
mean squared error of the `{-1, 1}` encoded targets. All leave-one-out alphas
must be positive, and the defaults are `0.1, 1.0, 10.0`. The classifier reuses
RidgeCV's Float64 spectral solve and casts the learned arrays to the feature
dtype. Sample weights can be scalars or arrays. Fit combines sample weights
with balanced or explicit class weights before the leave-one-out solve.
`score` returns accuracy, or subset accuracy for multilabel targets, with its
own optional sample weights.

Set `scoring` to a compatible registered name to score the full set of
held-out decisions once per alpha. This follows the pinned scikit-learn
leave-one-out classifier. Prediction-based scorers compare the row-wise
argmax of the encoded targets with the row-wise argmax of the decision
matrix. With binary labels, both matrices have one column, so
`scoring="accuracy"` scores every candidate at 1 and selects the first alpha.
For multilabel labels, the scorer also receives one class index per row.
Ranking scorers receive the Float64 decision matrix. Leave-one-out always
passes the combined weight vector, so scorers that reject sample weights
raise even when fit uses unit weights.

Features use Float32 or Float64. A rank-one or single-column target produces
vector predictions and sorted fitted classes in `label_dtype` (Int64 by
default). Use `DType.bool` for Boolean labels with the same target shapes.
Explicit class weight dictionaries use Int keys (0 for false, 1 for true).
A multilabel matrix uses integer 0/1 indicators so the typed `classes_`
array can hold the column indices. Multilabel weighting supports the balanced mode.

Pass `cv=5` for unshuffled stratified folds with binary or multiclass labels
and ordinary KFold with multilabel indicators. Use `cv=LinearCV(KFold(...))`,
`cv=LinearCV(splits)` with a `List[IndexSplit]`, or
`LinearCV.from_cursor(...)` to supply other fold arrangements. The parameter
record holds `Optional[LinearCV]`. Keyword updates also accept an integer count.

Explicit folds accept finite nonnegative alphas. They select the first alpha
with the highest mean validation score and refit a dense RidgeClassifier on
all samples. The default and `scoring="accuracy"` use subset accuracy for
multilabel indicators. Other names use the shared
`moxie.metrics.get_scorer` registry, subject to the scorer's target
and response requirements. For example, use `scoring="balanced_accuracy"`
or `"f1_macro"` for class predictions and `"roc_auc"` for binary decision
scores. The unsuffixed binary precision, recall, F1, Jaccard and average
precision scorers use positive label 1. Fit raises when the name is unknown
or requires probabilities, such as `"neg_log_loss"`.
Binary average precision uses the fitted fold estimator's class order to
orient its decision scores, including when the validation fold has one class.

Fit combines sample and class weights on the full target, then slices the
combined weights for fold fitting and for scorers that accept weights.
Scorers such as `"adjusted_rand_score"` evaluate without validation weights
while fitting still uses them. The shared search adapter gathers labels as
Int64 and slices weights in the feature dtype. Public classes and predictions
retain `label_dtype`, and public `score()` continues to return accuracy.

`alpha_` and `best_score_` are Float64 scalars. `coef_` has shape
`(n_features,)` for binary classification and `(n_targets, n_features)` for
multiclass and multilabel. `intercept_` is always an array of length
`n_targets`. With `store_cv_results=True`, the optional `cv_results_` array
holds squared weighted leave-one-out residuals by default and raw held-out
decisions with a named or callable scorer. Both use shape `(n_samples, n_targets, n_alphas)`
in candidate order, including a length-one target axis for binary
classification. Explicit folds require `store_cv_results=False`.
`get_classes()` returns an owned copy of `classes_`.

`get_params()` and `set_params(record)` use `RidgeClassifierCVParams`.
Keyword updates change supplied values, and the record can reset optional
values. Cloning copies configuration into an unfitted estimator.

### Callable classifier scoring

Implement `RidgeClassifierCVScorer` on a copyable struct. Pass it as
`scorer=` to `RidgeClassifierCV[dtype, label_dtype, MyScorer]`. Use either
`scoring` or `scorer` for a fit. The scorer returns a Float64 value to
maximize and receives the combined sample and class weights, including unit
weights when neither is supplied. It can ignore the weights. The callable is
part of the configuration and is copied on clone. Set `params.scorer = None`
to remove it.

```mojo
from moxie.base import NumericClassifierClasses
from moxie.linear_model import LinearClassifier, RidgeClassifierCV, RidgeClassifierCVScorer

struct ValidationAccuracy(RidgeClassifierCVScorer, Copyable):
    def score[E: LinearClassifier & NumericClassifierClasses](
        self, estimator: E, X: E.Input, y: E.Target,
        sample_weight: Optional[E.SampleWeight],
    ) raises -> Float64:
        return estimator.score(X, y, sample_weight)

var model = RidgeClassifierCV[DType.float64, DType.int64, ValidationAccuracy](
    cv=4, scorer=ValidationAccuracy(),
)
```

With explicit folds the scorer receives a fitted RidgeClassifier, validation
features, Int64 validation labels and weights in the feature dtype. With
`cv=None` it receives a read-only classifier over the Float64 held-out
decision matrix. The `X` argument is that matrix and `y` is the Int64
row-wise argmax of the encoded targets. The proxy returns these decisions
from `decision_function(X)`, the row-wise argmax from `predict(X)`, and
the sorted class indices from `get_classes()`. For a binary fit with one
decision column the proxy class index is always zero. Its accuracy uses
these encoded labels. The final estimator uses the fitted label domain.

## Validation

With the locked toolchain on PATH, run
`python families/linear_model/tools/check.py ridge_cv-test` followed by
`python families/linear_model/tools/check.py ridge_cv-parity-only`. Parity
loads the pinned scikit-learn Ridge, splitter, search and scorer sources and
compares both dtypes, all GCV modes, wide and tall designs, rank deficiency,
weighted fits, per-target selection, coefficient and diagnostic shapes,
ordered and shuffled folds, materialized indices, all named regression
scorers and a weighted estimator-aware callable for both selection modes.
The oracle also checks analytic errors
and predictions against independently refitted leave-one-out Ridge models.
Alpha selection is checked exactly. Numerical tolerances are
`2e-10` (Float64) and `4e-6` (Float32) for spectral factorization,
reduction order and Float32 fitting and scoring. The Float32 mean score of the
sensitive unregularized time-series case uses `2e-5` to account for rounding
amplified by the first fold's normal equations.

The classifier parity cases cover binary, column-vector, multiclass and
multilabel targets, weighted and unweighted fits, and tall, square and wide
designs. They check selected alphas, class order, predictions and accuracy
exactly. Coefficients, intercepts, decisions, best scores and stored residuals
use the same Float64 and Float32 spectral tolerances. Named leave-one-out
cases cover encoded binary, multiclass and multilabel targets, stored
decisions, ranking and label scorers, and combined sample and class weights.
Callable parity covers weighted fold and leave-one-out scores that read fitted
classes and decisions for binary, multiclass and multilabel data.

Explicit-fold classifier parity adds stratified counts, a shuffled KFold,
materialized time-series splits, a multilabel count using ordinary KFold,
weighted accuracy, binary ranking, multiclass and multilabel metrics,
weighted fitting with an unweighted scorer, zero alpha, tied scores and
invalid fold configurations. Fold coefficient and intercept comparisons use the same
dtype-dependent tolerances to cover the dense Ridge refit's rounding.
