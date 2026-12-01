# TunedThresholdClassifierCV

```mojo
from moxie.model_selection import TunedThresholdClassifierCV
from moxie.naive_bayes import GaussianNB, StringDomain

var model = TunedThresholdClassifierCV(GaussianNB[StringDomain](), store_cv_results=True)
var labels = model.fit(X_train, y_train).predict(X_test)
var cutoff = model.best_threshold_()
var curve = model.cv_results_()
```

For dense binary classification, the tuner fits independent clones on the
training folds and averages scores from the held-out folds on a shared cutoff
grid. It selects the first maximum. With the default `refit=True`, it also fits
a separate classifier on the full data. Fold-based `refit=False` requires one fold and
retains a classifier fitted on that fold's training indices.
`cv=5` is the default. Pass another integer for unshuffled stratified folds
or pass a `List[IndexSplit]` to use precomputed splits. A `Float64` `cv` in
`(0, 1)` creates one stratified shuffle split using that fraction for testing.
Pass `random_state=42` to reproduce the split on every fit, or leave the
seed unset and pass an application-owned `RandomState` to `fit(X, y, rng)`.
Each such call consumes one split from the stream and uses that split for
both tuning and the retained training subset when `refit=False`.

`cv` also accepts a copyable `CrossValidator` such as `StratifiedKFold(3)`
or `GroupShuffleSplit(1, random_state=42)`. The splitter takes an `Int`
sample count and returns a `SplitCursor`. The tuner obtains a fresh cursor
for each fit using the current sample count. For splitters taking
`IndexArray` targets, the tuner passes native Int64 array labels directly
and encodes other classifier labels as class codes. A custom splitter can
also take the classifier's copyable target type.

```mojo
from moxie.model_selection import GroupKFold

var tuner = TunedThresholdClassifierCV(
    GaussianNB[StringDomain](), cv=GroupKFold(3),
)
_ = tuner.fit(X, y, groups=groups.view())
```

The split target and groups are typed by the splitter. Use
`fit(X, y, groups=None, split_target=...)` to supply an explicit split target
without groups. The split target and groups go to the splitter, while the
classifier and scorer receive the original target labels. The concrete
splitter type is part of the tuner type. Cloning copies its configuration,
and `set_params` can replace it with another instance of the same type.
Configure any splitter seed on the splitter itself. Pass array metadata
with `.view()` to keep the original array in scope.

Pass an already fitted classifier with `cv="prefit", refit=False` to tune
on a separate validation set. Transfer the classifier when constructing the
tuner, then call `fit(X_validation, y_validation)` to score every validation
row. The tuner retains a fitted copy with the selected cutoff. Wrap a
move-only classifier in `FrozenEstimator` to share its fitted state. Provide
any validation weights as `score_weights`. Cloning the tuner follows the
wrapped classifier's clone contract, so an ordinary classifier must be
fitted again before it can serve as a prefit input.

The default objective is balanced accuracy. Pass `scoring="accuracy"`,
`"balanced_accuracy"`, or `"matthews_corrcoef"` to select a named objective.
Precision, recall, F1 and Jaccard support the `_macro`, `_micro` and `_weighted`
averages, for example `scoring="f1_macro"`.
Use the unsuffixed names `"precision"`, `"recall"`, `"f1"` and `"jaccard"` for
binary averaging with positive label `1` (or `True` for Boolean targets).
These names accept `score_weights` and require the positive label to be a
fitted class. Use a typed callback to score a different positive class.
For numeric labels, `"roc_auc"` and the `roc_auc_ovr`, `roc_auc_ovo`,
`roc_auc_ovr_weighted` and `roc_auc_ovo_weighted` aliases share the
binary ROC AUC objective. `"average_precision"` uses positive label `1`
and requires that label among the fitted classes. These objectives accept
`score_weights` and rank the hard predictions at each cutoff by numeric label
order, matching scikit-learn's threshold scorer.
`"neg_brier_score"` maximizes the negative Brier loss and `"d2_brier_score"`
maximizes the Brier skill score. Both accept `score_weights` and evaluate
the hard labels at each cutoff as probabilities, matching scikit-learn.
Use numeric labels 0 and 1 for these objectives. String labels and hard
predictions outside the probability range raise during fit.
`"neg_log_loss"` and `"d2_log_loss_score"` also interpret the hard predictions
as probabilities and accept `score_weights`. Use labels 0 and 1, or string
labels that parse to those probabilities. Non-numeric strings and predictions
outside [0, 1] raise during fit. Float32 labels retain Float32 clipping bounds.
`"top_k_accuracy"` accepts numeric labels and `score_weights`. It uses `k=2`,
so with two observed classes every valid cutoff scores 1, the metric warns,
and the tuner selects the first cutoff in the shared grid.
The named regression objectives also evaluate the hard class labels at each
cutoff. These are `r2`, `explained_variance`, `d2_absolute_error_score`,
`neg_max_error`, `neg_median_absolute_error`, `neg_mean_absolute_error`,
`neg_mean_absolute_percentage_error`, `neg_mean_squared_error`,
`neg_root_mean_squared_error`, `neg_mean_squared_log_error`,
`neg_root_mean_squared_log_error`, `neg_mean_poisson_deviance` and
`neg_mean_gamma_deviance`. All except `neg_max_error` accept
`score_weights`. Use numeric labels for `neg_max_error` and
`neg_median_absolute_error`. The other regression objectives also parse
numeric string labels. Each objective retains the metric's value constraints.
For example, Gamma and Poisson deviance require strictly positive predictions.
The native regression metrics evaluate the labels in Float64, so Float32
curves may differ in their last digits from scikit-learn.
Boolean array and list targets retain Boolean classes and predictions.
The tuner uses Boolean labels for classification scorers and widens them to
0 and 1 for partition and regression scorers. `neg_max_error` and
`neg_median_absolute_error` raise on Boolean subtraction, matching scikit-learn.
The `_samples` averages of precision, recall, F1 and Jaccard raise because
samplewise averaging requires multilabel targets.
The unweighted names are `positive_likelihood_ratio`,
`neg_negative_likelihood_ratio`, `adjusted_mutual_info_score`,
`adjusted_rand_score`, `completeness_score`, `fowlkes_mallows_score`,
`homogeneity_score`, `mutual_info_score`, `normalized_mutual_info_score`,
`rand_score`, and `v_measure_score`. Supplying `score_weights` to one of these
names raises `TypeError`. Unsupported names raise during fit.

A custom scorer is a noncapturing Mojo function returning `Float64`. It
receives the true labels, thresholded predictions and optional Float64 score
weights. The label representation comes from the estimator. A typed `pos_label`
selects the positive class and defaults to the second fitted class for
callbacks and names without a built-in positive label. The fitted cutoff
retains the orientation used during tuning. Use
`fit(X, y, sample_weight=weights)` for base-estimator weights or
`fit(X, y, fit_weights=..., score_weights=...)` to supply weights independently.
`score(X, y)` returns accuracy on the thresholded predictions.

Use `fit(X, y, metadata={"train_weights": weights}, score_weights=...)` when
the classifier requests its fit weights under an alias. A routing-capable
classifier pipeline can request separate weights for its scaler and classifier.
The dictionary uses the wrapped estimator's native weight type, a Float32
or Float64 vector or a `List[Float64]`. Each fit weight must have one value
per input row and is selected in training-fold
order. The full-data refit receives the full fit weights, and a retained
training-fold estimator uses that fold's weights. The separate Float64
`score_weights` vector follows held-out rows.

For named scorer weights, call
`set_tuning_score_request(sample_weight="validation_weights")`, then pass that
key in the same `metadata` dictionary. This configures the scorer used during
tuning. The request is preserved by `clone` and set independently of
`set_params`. The default declines named score weights. Pass `True` to
request the standard `sample_weight` key, `False` to decline it, or `None`
to require an explicit request when that key is supplied. If the classifier
and scorer request the same key, both consume it on their respective rows.
Pass each scorer weight vector once, either by its requested key or via
`score_weights`. The tuner converts named weights to the scorer's Float64
representation. When the classifier has no fit weight routing, the dictionary
accepts Float64 vectors.

Keys with no consumer and unset `sample_weight` requests raise before fitting.
In prefit mode the scorer receives weights for the validation set, and the
classifier is already fitted. When the classifier supports fit weight routing,
a parent Pipeline can forward its fit weights and the held-out scorer weights
through `FitWeightRouter`.

`thresholds=100` is the default. Pass a positive count or a finite,
nondecreasing Float32 or Float64 vector. Automatic grids use the selected
response dtype of each fold. When response dtypes differ, the shared grid uses
the wider dtype of the two folds that supply its endpoints. Explicit grids
retain their dtype during tuning and comparisons use the wider dtype.
The learned cutoff and recorded threshold vector expose Float64, which
represents either input dtype exactly.
The fitted curve is available after a successful fit with
`store_cv_results=True`. `cv_results_()` returns an owned snapshot.

`response_method="auto"` prefers probabilities and falls back to decision
scores. Each fitted fold chooses its response independently. A search inside
the tuner can therefore use probabilities in some folds and decision scores
in others. `predict` chooses the response from the retained classifier and
applies the learned cutoff. An explicit response method must be available on
the classifier being evaluated.
The available probability, log-probability and decision methods forward to
`estimator_()`.
`classes_()` returns owned ordered labels, and `get_n_features_in()` forwards
the feature count when the classifier exposes it.

`get_params()` and fluent `set_params(params)` exchange typed configuration.
The `scoring` field is a variant containing a scorer name or an optional
callback. Assign a name directly, as in `params.scoring = "accuracy"`.
Clone copies configuration into an unfitted tuner. A successful fit replaces
the learned cutoff, classifier and stored curve. A failed fit preserves them.

The implementation runs serially. Score weights can use the typed
`score_weights` argument or the named request above. Splitter groups use
`groups=`; the splitter interface has no named group request.

From the repository root, after dependency assembly, compile and run the
focused parity fixture with the locked Mojo toolchain and the pinned sklearn
oracle on `PYTHONPATH`.

```sh
mojo build -O3 --fp-mode=contract=off -I builds/deps \
  families/model_selection/tests/test_threshold_fit.mojo -o builds/test_threshold_fit
python families/model_selection/tests/threshold_fit_parity.py builds/test_threshold_fit
```

The fixture checks learned cutoffs, curve scores, refitted responses and
predictions. It uses absolute tolerance `2e-12` for Float64 calculations to
allow rounding in fitting and interpolation. Float32-label log-loss scores
allow `2e-6` because the native log metric accumulates Float64 log terms and
scikit-learn rounds those terms to Float32. Explicit Float32 cutoffs are compared
exactly after widening. Predictions are checked exactly.

The composition check compares tuned cutoffs, scores and predictions over
an SVC pipeline and a grid search whose winners change probability availability
across folds. It compares every point of the latter's automatic and explicit
curves. It also checks fixed thresholds over pipelines and both searches with
probability enabled and disabled. Thresholds and mixed-response scores allow
absolute errors of `1e-12` for floating-point arithmetic. The pipeline score
allows `1e-15`. Labels must match exactly.

With live sources assembled, run the following in the locked environment
with the pinned scikit-learn source on the Python import path.

```sh
mojo build -O3 --fp-mode=contract=off -I builds/deps \
  tests/pipeline/test_threshold_probability.mojo -o builds/threshold_probability
python tests/pipeline/threshold_probability_parity.py builds/threshold_probability
```
