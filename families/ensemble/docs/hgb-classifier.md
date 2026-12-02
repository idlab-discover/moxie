# Dense histogram gradient boosting classification

`moxie.ensemble.HistGradientBoostingClassifier` learns binary and multiclass
log-loss models from numerical NuMojo arrays. Feature rows may contain NaNs
and may be strided. Features and numerical labels default to Float64. Use
`feature_dtype=DType.float32` for Float32 features, or set `label_dtype` to
Float32 or Int64 to preserve those label types. Select `string_labels=True`
for `moxie.utils.multiclass.StringTarget` inputs and predictions. A rank-one target or
a single target column supplies one label per sample.

```mojo
from moxie.ensemble import HistGradientBoostingClassifier

var model = HistGradientBoostingClassifier(
    max_iter=80, min_samples_leaf=5, class_weight=String("balanced"),
    early_stopping=True, random_state=42,
)
_ = model.fit(X, y)
var probabilities = model.predict_proba(X_test)
var margins = model.decision_function(X_test)
var labels = model.predict(X_test)
```

`classes_` contains sorted labels. `predict_proba` returns a rank-two Float64
array in that class order. A one-class fit retains the reference's two-column
binomial output. `decision_function` returns a Float64 vector for one or
two classes, or a matrix with one column per class for multiclass data.
`staged_predict`, `staged_predict_proba`, and `staged_decision_function` return
owned lists of snapshots in boosting order. `score` returns accuracy and accepts
optional sample weights.

Training accepts nonnegative Float64 sample weights. Class weights may be
`None`, `"balanced"`, or a `Dict[Int64, Float64]`. The pinned scikit-learn
revision applies the mapping after encoding, so its keys are zero-based
positions in sorted `classes_`. The balanced factors use row counts before any
split and multiply any supplied training weights. Explicit validation weights
are used as supplied. Binary fits support monotonic constraints by feature
position. All fits support per-node feature subsampling, interaction constraints,
and [explicit categorical columns](hgb-categorical.md).

Early stopping defaults to `"loss"`, the negative training objective
computed from raw margins. The optional string
`scoring` accepts `"accuracy"`, `"balanced_accuracy"`, `"neg_log_loss"`,
`"neg_brier_score"`, `"d2_brier_score"`, and `"d2_log_loss_score"`. Set
`scoring=None` for the classifier's default accuracy score. For `"precision"`,
`"recall"`, `"f1"`, and `"jaccard"`, the positive label is the numeric value 1.
A binary or single-class model must include that label among its fitted classes.
Add `_macro`, `_micro`, or `_weighted` to any of these four scorer names to
score binary or multiclass targets, including strings. The `_samples` variants
raise because sample averaging requires multilabel targets. Each metric uses
the supplied training and validation weights.

`scoring="matthews_corrcoef"` uses predicted labels and sample weights for
binary and multiclass targets, including strings. A zero covariance
denominator gives a score of 0. When a scored split has the same single
label in its targets and predictions, the metric emits a `UserWarning`
diagnostic to stderr.

`"positive_likelihood_ratio"` and `"neg_negative_likelihood_ratio"` score
predicted labels using the higher sorted class as positive, including for
string labels. The targets and predictions together must contain exactly two
distinct labels in each scored split. A zero false-positive or true-negative
count uses the reference replacement of 1 for the corresponding ratio and
emits an `UndefinedMetricWarning` diagnostic to stderr. The negative
likelihood ratio scorer negates its result. As in scikit-learn, a scored
split with sample weights raises a Mojo `Error` with a `TypeError` prefix.
Training weights can also come from `class_weight`.

The probability scorers use `predict_proba`. Log loss clips probabilities at
Float64 epsilon, and Brier scoring uses the binary half-scale convention.
Log-loss scoring and multiclass Brier scoring require every fitted class to
appear in the targets of each scored split. Binary Brier scoring accepts a
holdout with one of the two classes. For a numeric split with one observed
label, Brier scoring infers the positive label from that value. A one-class
model uses its first probability column as the positive response. Binary
Brier scoring with string labels raises because the scorer requires an
explicit positive label for strings.

`"d2_brier_score"` reports one minus the ratio of the model's Brier loss to
the loss of a constant predictor using the scored split's weighted class
proportions. It follows the same class requirements as `"neg_brier_score"`
and supports multiclass string labels. A one-row split records NaN and emits
an `UndefinedMetricWarning` diagnostic to stderr. A zero baseline loss
records negative infinity, or NaN when both losses are zero, and emits a
`RuntimeWarning` diagnostic to stderr.

`"d2_log_loss_score"` compares log loss against a constant predictor based on
the scored split's weighted class proportions. It supports binary and
multiclass targets, including strings. A one-row split records NaN and
emits an `UndefinedMetricWarning` diagnostic to stderr. Larger splits must
contain every fitted class and at least two distinct labels.

The ranking scorers `"roc_auc"` and `"average_precision"` read decision
margins. Binary average precision uses the numeric label 1 and reverses
the margins when that label sorts first. Multiclass average precision
uses macro averaging. Plain ROC AUC supports binary classification.
Use `"roc_auc_ovr"` or `"roc_auc_ovo"` for multiclass probabilities with
macro averaging. Append `_weighted` to weight by class prevalence for
one-vs-rest or pair prevalence for one-vs-one.
Multiclass one-vs-one ROC AUC requires unweighted scoring data. Multiclass
ranking requires every fitted class in each scored split. Binary ROC AUC
records NaN when only one target class is observed.
The `"top_k_accuracy"` scorer uses the two highest decision margins and
breaks ties in favor of the later class in `classes_`. Each scored split must
contain all fitted classes and at least two distinct labels. With two classes,
every row counts as a hit and the metric emits an `UndefinedMetricWarning`
diagnostic to stderr.

The clustering agreement scorers `"adjusted_rand_score"`, `"rand_score"`,
`"fowlkes_mallows_score"`, `"homogeneity_score"`, `"completeness_score"`,
`"v_measure_score"`, `"mutual_info_score"`, `"adjusted_mutual_info_score"`,
and `"normalized_mutual_info_score"` compare the partitions formed by the
true and predicted labels. They work with numeric and string labels and are
invariant to label permutations within either partition. Each scored split
must be unweighted. Explicit weights, class-derived training weights, and
explicit validation weights cause a Mojo error with a `TypeError` prefix
when the corresponding split is scored.

The classifier uses a seeded, stratified sample of 10,000 rows to calculate
training scores when the training split exceeds that size. Loss scoring uses
the entire training split, and all scorers use the entire holdout.

The default `early_stopping="auto"` activates above 10,000 rows. With early
stopping enabled, the default holdout is a seeded stratified split. Supply a
fraction or count in a `Variant[Int, Float64]`, set `validation_fraction=None`
to monitor the training score, or supply both `X_val` and `y_val` to use
explicit validation data. Each score history starts with the intercept-only
score and gains one entry per fitted iteration. A fresh fit with early
stopping disabled records empty histories.

`get_params()` returns a typed copy. Pass the edited record to `set_params()`
before refitting. Configuration updates and failed fits preserve the current
fitted model. `moxie.base.clone` makes an unfitted estimator. Learned counters
start at zero. Verbose fits emit native progress lines. Named tables support
[stored categorical columns and feature names](hgb-categorical.md).

Set `warm_start=True`, increase `max_iter` through the parameter record, and
refit on the same data to continue boosting. The first fit's baseline, trees,
holdout seed, feature-sampling state, and score histories carry forward.
New tree settings such as `max_depth` apply to the added stages. Continuation
uses the original random stream even if `random_state` changes. An equal
`max_iter` adds zero stages. A smaller value or a different feature count
raises `ValueError` and preserves the current fitted model. Classifiers also
require the same sorted labels to preserve the meaning of retained tree
outputs. Set `warm_start=False` to fit a fresh model with the current parameters.

## Validation

With locked Mojo 1.0.0, run from the Moxie root.

```sh
PYTHONDONTWRITEBYTECODE=1 python families/ensemble/tools/check.py hgb-classifier
```

Native contracts check typed and strided inputs, fluent weighted fitting,
Float64 pipeline composition, cloning, refits, and invalid inputs. Public
parity uses scikit-learn revision `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
Fitted attributes, label predictions, stage counts and stopping iterations
must match exactly. Decisions, probabilities, and early-stopping scores
use absolute and relative tolerances of 1e-12 for reduction and math rounding.

The classifier reuses the family grower, classification loss and row gather,
the model-selection stratified splitter and its class quota calculation, and
the native classification metrics. Label scorers use the encoded classes.
The likelihood-ratio scorers delegate to the shared `class_likelihood_ratios`
metric without supplying the fitted label set, so it infers labels from each
scored split. Its zero-support behavior follows the
[shared likelihood-ratio contract](../../../docs/metrics/classification.md#class-likelihood-ratios).
Clustering scorers call the shared clustering metrics with encoded labels.
Binary precision, recall, F1, and Jaccard resolve the numeric positive label before
scoring, as does binary average precision. Ranking delegates tie handling,
sample weights, and averaging to the shared ranking metrics. Ranking and
probability scorers borrow the raw margins for full splits and gather only
the selected rows for the 10,000-row subsample.
Numax's tensor argmax requires separate tensor storage. The leaf partition update
writes into a strided NuMojo margin column. The loss fills column-major
derivative spans so the same grower can consume a class
column without copying it. Training updates each margin column directly from
leaf partitions. NuMojo's eager gather and arithmetic on a materialized column
would copy the input or allocate an intermediate per tree. Traversal, class
selection and margin updates operate directly on the existing storage.
Probability scoring reuses the classifier's probability conversion on the
scored rows. D² log loss delegates to the shared metric using encoded labels.
Negative log loss and Brier scoring reduce per-row scores with the existing
weighted mean.
Log-loss clipping and the Numax Float64 logarithm operate on one probability
per row. Brier scoring compares each probability to the corresponding target
indicator as it accumulates the row score. D² Brier reuses this calculation
and reduces the constant predictor's loss from class masses and row weights.
Numax's weighted `bincount` requires converting both targets and weights to its
tensor storage. The native accumulation uses the existing strided arrays and
needs no one-hot target or baseline probability matrix.

Continuation replays retained raw-tree predictions to initialize training and
validation margins. The tree snapshots retain their fitted thresholds, and the
fit keeps one accumulated raw prediction array per split. Continuation copies
the retained trees while fitting so a failed fit can preserve the previous model.
