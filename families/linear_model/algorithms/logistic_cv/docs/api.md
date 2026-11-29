# Dense LogisticRegressionCV

`LogisticRegressionCV[dtype, label_dtype]` fits binary and multinomial
logistic regression with Float32 or Float64 features, sorted Boolean or
integer-valued numeric labels, and array or scalar sample weights.
Use `label_dtype=DType.bool` for Boolean targets. Classes and predictions
retain the target dtype, and explicit `ClassWeight` uses integer keys 0
for false and 1 for true, as in the native LogisticRegression API.
L-BFGS is the default solver.
L-BFGS, `newton-cg`, `newton-cholesky`, and `sag` support L2 regularization.
`saga` supports L2, L1, and elastic net for binary and multinomial fits.
`newton-cd` supports binary fits with L2, L1, or elastic net, and
`newton-cd-gram` supports the same penalties for binary and multinomial fits.

Binary `liblinear` supports primal L1, primal L2 and dual L2. Set
`dual=True` for dual L2. Every training fold must contain both classes,
and all C candidates must be finite. With the default penalty, supply
an all-zero or all-one ratio grid, or omit it for L2. Set `random_state` to a native integer
seed for reproducible paths with serial or parallel folds. Omitting the
seed uses the shared default random stream.

```mojo
from moxie.linear_model import LogisticRegressionCV

var model = LogisticRegressionCV(
    Cs=[0.01, 0.1, 1.0, 10.0], l1_ratios=[0.0, 0.5, 1.0],
    solver="newton-cd-gram", cv=5, scoring="neg_log_loss",
)
var probabilities = model.fit(X, y).predict_proba(X)
```

An integer `Cs` generates that many log-spaced strengths from 1e-4 to 1e4
and defaults to 10. Explicit strengths are evaluated in the supplied order.
Solvers that support unpenalized fits accept positive infinity as a candidate.
An integer `cv` defaults to five unshuffled stratified folds. Pass a `LinearCV` with a
`KFold` or explicit native splits to choose another partition. Use
`LinearCV.from_cursor` to supply splits from a native splitter with metadata.
`n_jobs` controls independent fold workers. Pass `l1_ratios` as a nonempty
`List[Float64]` with ratios in [0, 1]. Omit it to search L2 only. The
ratio determines L2 (0), L1 (1), or elastic net (a value between them).
Each fold starts a separate path for each ratio and warm-starts successive
C values in the supplied order. LIBLINEAR starts each candidate fresh and
draws a new solver seed at each C. SAG and SAGA carry both coefficients
and gradient history across C values. They use the maximum squared row norm
over the full input for all fold step sizes. The full-data refit uses the
averaged starting coefficients and starts with fresh gradient history.

Set an integer `random_state` for reproducible SAG and SAGA paths with serial
or parallel folds. Each fold and ratio starts the same stream and advances
it once per C. With no seed, Moxie draws seeds from the shared stream in
fold, ratio, C order before scheduling fold workers.

For multinomial SAG/SAGA, every fold uses the full class axis, including
when its training indices omit the highest encoded class. In that case the
pinned Cython solver derives its class stride from the training labels and
can write coefficients into the wrong class slots.

The deprecated `penalty` keyword defaults to `"deprecated"`, which selects
the objective by ratio as described above. Explicit `"l2"` and `"l1"` fix the
objective for every candidate. A supplied ratio grid still determines the
ratio axis and the ratio reported after refit. Explicit `"elasticnet"`
requires a nonempty grid of ratios in [0, 1]. Moxie accepts these string
options without Python deprecation warnings.

The label scorers include `"accuracy"`, `"balanced_accuracy"`, and
`"matthews_corrcoef"`. Balanced accuracy averages
class recall over classes with validation support. Matthews correlation uses
the classification confusion counts for binary and multinomial targets.
Balanced accuracy uses the supported class recalls without a warning for
predicted-only classes.

`"precision"`, `"recall"`, `"f1"`, and `"jaccard"` use binary
averaging. For a binary fit, the second sorted class is positive during
fold scoring. Public `score` uses the named scorer's original-label
default of 1, which must be one of the fitted labels for a binary estimator.
Multiclass targets require `_micro`, `_macro`, or
`_weighted` suffixes. These variants use all fitted labels during fold
scoring and infer labels from targets and predictions in public `score`.
The `_samples` variants raise because they require multilabel indicators.
Moxie supports the qualified binary-fit variants. The pinned scikit-learn
fold wrapper passes the `pos_label` keyword twice for those variants.

These scorers accept sample weights. The confusion, precision, recall, F1,
and Jaccard scorers reject all-zero weight vectors under the native metrics
contract.
Omitting `scoring`, passing `None`, or using the pinned reference's `"warn"`
spelling selects accuracy. Moxie accepts `"warn"` without a Python
deprecation warning.
Fit computes class weights once over the full training data and uses the
resulting sample weights for both fold training and validation. `"neg_log_loss"`
validation uses the full fitted class order even if a test fold omits a
class. The public `score(X, y, sample_weight=...)` uses the configured
scorer and scores the supplied data using only the weights passed to it.
Both `"neg_log_loss"` and `"d2_log_loss_score"` use probability columns in
fitted class order. Their public `score` requires targets containing all
classes so the metric can infer the column order from `y`.

`"neg_brier_score"` maximizes the negative mean squared probability error.
`"d2_brier_score"` measures the improvement over the error from predicting
the weighted class frequencies. Binary fits score the second probability
column. Folds use the second fitted class as positive, and public `score`
uses the metric's numeric positive-label inference from `y`.
Multiclass Brier scoring uses all fitted probability columns. Fold scoring
supplies the fitted class order even if a validation class is missing. Public
multiclass `score` infers that order from the supplied targets.
All four probability-loss scorers support sample weights and reject all-zero
weight vectors under the native metrics contract. D² scores return NaN for a
public score with fewer than two samples. A zero Brier baseline follows IEEE
division. Fit raises for nonfinite validation scores.

Use `"roc_auc"` to rank binary decision margins. The probability-based
scorers `"roc_auc_ovr"`, `"roc_auc_ovr_weighted"`, `"roc_auc_ovo"`, and
`"roc_auc_ovo_weighted"` rank the second sorted class probability for
binary fits. On multiclass fits they use one-vs-rest or one-vs-one averaging.
The weighted variants average by class support or pair prevalence. Sample
weights are supported for binary and one-vs-rest scores. On multiclass fits
one-vs-one scoring raises if fit receives sample or class weights, or if
public `score` receives sample weights. Binary ROC AUC rejects an all-zero
weight vector under the native ranking contract.

ROC AUC validation uses the global class order. A multiclass one-vs-one fold
uses the pairs present in that fold. Weighted one-vs-rest skips classes
with zero support. An undefined AUC can return NaN in public `score`.
During fit, Moxie raises for nonfinite fold scores to keep candidate
selection defined. Public multiclass `score` requires the full set of
classes so the metric can infer the probability column order.

`"average_precision"` uses binary decision margins and macro averaging of
classwise precision-recall areas for multiclass decision matrices. Binary
folds treat the second sorted class as positive, including when the validation
fold contains a single class. Public binary `score` uses original label 1
and reverses the decision margin when that label is the first sorted class.
Multiclass average precision requires every fitted class in the scored
targets to infer the decision columns. The native ranking metric requires
at least one nonzero weight.

`"top_k_accuracy"` uses the two highest decision values, with ties favoring
the higher class index. Validation uses the fitted class order, so test
folds can omit classes. Public `score` infers the order from the targets
and requires every class to be represented. For binary fits, top-two
accuracy is always 1 with a nonzero weight total and emits an
`UndefinedMetricWarning` on stderr. Both ranking scorers accept sample weights.

Use `"positive_likelihood_ratio"` and `"neg_negative_likelihood_ratio"` for
binary targets. The ratios use the sorted labels observed across the targets
and predictions. When there are no false positives, the positive scorer uses
`1.0`. When there are no true negatives, the negative scorer uses `-1.0`.
The native metric reports the corresponding warnings on stderr and requires
two observed labels. Fit rejects nonfinite validation scores.

The partition scorers are `"adjusted_rand_score"`, `"rand_score"`,
`"fowlkes_mallows_score"`, `"homogeneity_score"`, `"completeness_score"`,
`"v_measure_score"`, `"mutual_info_score"`,
`"adjusted_mutual_info_score"`, and `"normalized_mutual_info_score"`.
They compare target and predicted groupings and accept folds with missing
classes. Use one-dimensional targets or one-column target matrices.

The likelihood-ratio and partition scorers raise if fit receives
`sample_weight` or `class_weight`, since both produce validation weights in
the reference. Public `score` also rejects `sample_weight`.

Regression scorers take numeric predictions from `predict`. The supported
names are `"r2"`, `"explained_variance"`, `"d2_absolute_error_score"`,
`"neg_max_error"`, `"neg_mean_absolute_error"`,
`"neg_median_absolute_error"`, `"neg_mean_absolute_percentage_error"`,
`"neg_mean_squared_error"`, `"neg_root_mean_squared_error"`,
`"neg_mean_squared_log_error"`, `"neg_root_mean_squared_log_error"`,
`"neg_mean_poisson_deviance"`, and `"neg_mean_gamma_deviance"`.

Folds score the sorted class indices starting at zero. Public `score` uses
the original numeric labels, so label spacing can change the reported loss.
Logarithmic errors require targets and predictions greater than -1. Poisson
deviance requires positive predictions and nonnegative targets. Gamma
deviance requires both to be positive, so any fold containing the lowest
class as a target or prediction raises. These checks also apply to public
scores on the original labels.

`"neg_max_error"` raises if fit receives sample or class weights, or if
public scoring receives sample weights. The other regression scorers use
effective validation weights when fit receives them and explicit score
weights in public scoring. They follow the
[native regression metrics contract](../../../../../docs/metrics/regression.md),
which rejects all-zero weights and accumulates in Float64. Fold scores use
the feature dtype for storage. Fit rejects nonfinite validation scores.

The default `refit=True` selects the first
maximum of summed fold scores. Warm-start solvers average that candidate's
parameters across folds to initialize the full-data refit. Ties follow the
input C order, then the input ratio order. For LIBLINEAR, the fold fits
use the configured `dual` and `intercept_scaling` settings. The full-data
refit starts fresh in primal mode with unit intercept scaling, matching the
pinned scikit-learn call. With `refit=False`, each fold
selects its own first maximum. The final parameters, `C_`, and elastic net
`l1_ratio_` are averages of those selections. For `refit=False`, the pinned
reference reports `l1_ratio_=0` for fixed penalties with a supplied ratio grid
and for an all-L1 grid with the default penalty. An explicit `"l1"` penalty
with the ratio grid omitted reports `l1_ratio_=1` in either refit mode.

`get_params` returns `LogisticRegressionCVParams`. Use keyword `set_params`
for partial updates, such as `model.set_params(Cs=5, cv=3).fit(X, y)`.
For an explicit C grid or ratio grid in a keyword update, pass a typed
`List[Float64]`. For configured splits, pass a `LinearCV`. Use the parameter
record with `set_params(params)` to clear optional fields such as `scoring`
or `l1_ratios`. Both forms return a mutable borrow for chaining.
Cloning copies only configuration. Each successful fit installs new learned state.
A failed fit preserves the fitted model. Prediction, decision scores,
probabilities, log probabilities, and learned class/parameter shapes match
the dense LogisticRegression interface.

The estimator fields use the reference layout selected by
`use_legacy_attributes=False`. `C_` and `l1_ratio_` are Float64 scalars.
`Cs_`, `scores_`, and `coefs_paths_` use the feature dtype. `n_iter_` uses
Int32. `coefs_paths_` has shape
`(folds, ratios, Cs, outputs, features + fit_intercept)`. The last parameter
is the intercept when fitted. Binary paths have one output for the second
sorted class. `scores_` and `n_iter_` have shape `(folds, ratios, Cs)`.
The ratio axis uses the numeric Float64 grid in `l1_ratios_`. An omitted grid
uses `[0.0]` for L2 and `[1.0]` for L1 in place of the reference's `[None]`.

Call `model.legacy_attributes()` after fitting to get an owned
`LogisticRegressionCVLegacyAttributes[dtype, label_dtype]` snapshot of the
pinned legacy layout. A method gives both layouts fixed types in Mojo.
In the snapshot, `coefs_paths_` and `scores_` are dictionaries keyed by the
original labels in their label dtype. Binary fits use the second sorted label
as the only key. For each key, paths have shape `(folds, Cs, ratios, parameters)`
and scores have shape `(folds, Cs, ratios)`. The Int32 iteration array has shape
`(1, folds, Cs, ratios)`. These shapes include the ratio axis when a grid was
supplied at fit, even for a single candidate. An omitted grid removes that
axis. The snapshot allocates its arrays on demand and raises `NotFittedError`
before the first successful fit.

The legacy `C_` is a Float64 array and `l1_ratio_` is a
`List[Optional[Float64]]`. Both have one value per coefficient row, with the
selected value repeated for multiclass fits. An omitted grid gives
`l1_ratios_` a single empty optional. In that case the snapshot reports a
selected ratio of `None` after a refit and `0.0` when averaging folds,
matching the pinned legacy behavior.

### Custom scoring

Implement `LogisticRegressionCVScorer` for a copyable Mojo scorer and pass its
type as the third estimator parameter. Supply the scorer value with `scorer=`.
For example, `LogisticRegressionCV[dtype, DType.int64, MyScorer](scorer=MyScorer(...))`
uses it for candidate validation and public `score`. The `scoring=` keyword
continues to accept names. Supplying both raises an error. Use the typed
`LogisticRegressionCVParams[MyScorer]` returned by `get_params` to change or
clear the scorer. A clone copies scorer configuration and starts unfitted.

The scorer's generic `score[E: ProbabilisticLinearClassifier & NumericClassifierClasses]`
method borrows a fitted classifier, `X: E.Input`, `y: E.Target`, and
`sample_weight: Optional[NDArray[DType.float64]]`, and returns a Float64
score. Higher scores are better. The classifier exposes the ordered classes,
predictions, decision margins, and probabilities. During fold validation,
both the target vector and the classifier's classes use sorted Int64 class
indices starting at zero. During public scoring, the classifier is the fitted
CV estimator and its classes and the supplied targets use the original label
dtype. A scorer can use `E.ClassLabelDType` to handle both. Use the response
methods to evaluate the classifier. Calling its own `score` from the callback
would recurse during public scoring.

A fold receives its share of the effective fit weights, including any
class-derived weights. A public score receives only the weights explicitly
passed to `score`. The weight argument is empty in either call when there
are no corresponding weights. The scorer may be called concurrently when
`n_jobs` enables parallel folds, so a scorer sharing mutable state must
synchronize that access. A scorer error or a nonfinite fold score aborts fit
and preserves the previously fitted state. The [custom-scoring contract](../tests/custom_scoring.mojo) implements a probability-based scorer.

## Validation

With the locked environment active, run the focused checks from the repository root.

```sh
MOXIE_MOJO_FLAGS='-O1 --fp-mode=contract=off' python families/linear_model/tools/check.py logistic_cv-test
python families/linear_model/tools/check.py logistic_cv-parity-only
```

The [Boolean composition test](../tests/boolean_composition.mojo) runs both
logistic estimators after StandardScaler with Float32 and Float64 features.
Compile it against the assembled public namespace.

The differential check loads the estimator, loss, Newton solvers, and stratified splitter
from scikit-learn revision `4358542a1bd39af2e7e1cbace8b9fed067473c5b`. It
compares paths, selected strength, held-out scores and final predictions on
binary and multinomial fixtures. It covers ordered grids, a fold that lacks a
global class, weighted fits, tied scores, one-iteration budgets, and refit
versus averaging. Boolean fixtures cover a default-solver refit and weighted
fold averaging with negative log loss. Confusion-based scorer cases cover
weighted and unweighted folds, including a test fold with one class, and
weighted public scores.
Legacy penalty cases cover fixed and mixed ratios, omitted
ratios, solver compatibility, and both refit modes.

Legacy snapshot checks compare the class keys, array shapes, strengths, ratios,
paths, scores, and one-iteration counts against `use_legacy_attributes=True`.
They cover binary and multinomial layouts with omitted, singleton, and mixed
ratio grids. Path and score comparisons share the solver tolerances below.

Scoring comparisons load the pinned classification and ranking metrics, scorer,
and response handling. They cover the supported scorer names, the legacy default spelling,
weighted single-class validation folds, and cases where the chosen scorer
changes the selected C. ROC AUC cases cover binary and multiclass targets,
refit and fold averaging, zero-weight samples, and folds missing one fitted
class. Precision, recall, F1, and Jaccard cases cover label 1, arbitrary
integer labels, all supported averages, and weighted folds missing fitted
classes. The binary qualified oracle drops the duplicate `pos_label`
keyword after checking the pinned failure. Nonbinary averages ignore the
positive label. Average precision and top-two accuracy compare decision-margin
scores in both dtypes, with weighted folds and public scores. The cases
exercise binary label 1 in both class positions, single-class binary
validation, and missing multiclass fold labels. Probability-loss cases cover
binary and multiclass targets, effective fit weights, weighted public scores,
refit and fold averaging, and validation folds that omit fitted classes.
Likelihood-ratio and partition comparisons cover signed labels, refit and
fold averaging, and rejection of sample and class weights. Partition cases
also include a test fold containing just one class.
Regression cases exercise signed and shifted labels, encoded fold scores,
original-label public scores, weighted and unweighted medians, and deviance
domains. Float32 regression scores also allow a relative tolerance of 2e-6
for differences from the reference's Float32 metric arithmetic. This matters
for mean absolute percentage error on zero-valued class indices. With
`refit=False`, the average of the selected strengths can differ by one
Float32 rounding step. Custom scorer comparisons use a weighted mean of
the predicted probability assigned to each row's observed class, with a
label-dependent offset and a second offset for absent weights. They cover
unweighted fits, class weights alone, sample weights alone, and both, with
binary and multinomial data and both refit modes. The probability-loss
score tolerances and the Float32 averaged-strength rounding bound also
apply to these cases, which compare each fold's winning candidate exactly.
Score comparisons use absolute
tolerances of 3e-7 for Float32 and 3e-12 for Float64. Probability-loss
comparisons use 2e-6 for Float32 and 2e-8 for Float64 to account for differences
in probabilities and loss accumulation. The Float32 scorer fixtures use
`tol=1e-5` for the pinned Newton-Cholesky line search. Those fixtures allow
absolute differences of 6e-6 for final parameters, 2e-5 for decisions, and
3e-6 for probabilities.

The default tolerance can stop L-BFGS at different points on the regularization
path. Default path comparisons use absolute bounds of 8e-3 for Float32 and
3e-3 for Float64. With the tighter test tolerance, the respective path bounds
are 3e-3 and 2e-5. The Float32 native objective in scikit-learn rounds
intermediate values. Moxie uses Float64 solver arithmetic and compares final
Float32 probabilities within 4e-4. One default Float32 fold and candidate
changes a single held-out prediction. The parity test verifies that both
decision values are within 1e-3 of zero and independently checks the accuracy
of each path at that candidate.

The Newton path checks allow a maximum absolute error of 5e-3 for default
Float32 paths and 3e-3 for default Float64 paths. The default stopping
tolerance and Float32 arithmetic can change the iteration at which a candidate
converges. The tighter test tolerance uses the same path bounds as for
L-BFGS. Final Newton coefficients, intercepts, and decision values agree within
3e-6, and probabilities within 5e-7.

The coordinate-Newton check exercises mixed grids, pure L1, weighted fits,
fold averaging, ties, and both intercept settings using the pinned Cython
coordinate engine. Absolute bounds are 1e-5 for paths, 2e-6 for final
coefficients and intercepts, 5e-6 for decisions, and 5e-7 for probabilities.
Two unpenalized Float32 multinomial Gram cases use the pinned Float64 oracle
because the reference promotes its Newton step and then fails on mixed
dtypes. Accuracy can change at a decision boundary when the solvers round an
almost-zero intercept or class margin differently.

The binary LIBLINEAR checks use the pinned sklearn wrapper and C++ engine.
They cover primal L1, primal L2, dual L2, explicit penalties, weighted and
scaled intercepts, fold averaging, and two-iteration budgets. The short
budgets check fold iteration counts and exercise the seeded solver paths.
Absolute tolerances are 2e-6 for paths, coefficients, intercepts, and
probabilities, and 5e-6 for decisions. The Mojo wrapper widens Float32 inputs
for the engine and returns arrays in the feature dtype.

The SAG/SAGA checks use the pinned Cython engine, dataset sampler, and
row-norm helper. They exercise weighted binary and multinomial fits,
mixed and fixed penalty grids, an outlier excluded from one training fold,
an absent class, and refit versus fold averaging. Float64 comparisons use
an absolute tolerance of 2e-12 for paths, coefficients, intercepts,
decisions, and probabilities, with exact epoch counts. Two-epoch Float32
fixtures use a 3e-6 absolute tolerance and exact epoch counts. Longer Float32 paths use 1.5e-3
for paths, 2e-4 for final coefficients and intercepts, 5e-4 for decisions,
and 5e-5 for probabilities. The pinned Float32 implementation rounds the
lazy coefficient updates and can stop at a different epoch. These fixtures
also require exact epoch counts and a 2e-7 absolute bound on paths and
probabilities against the pinned solver running on the same data widened
to Float64. Final class predictions are compared exactly.
