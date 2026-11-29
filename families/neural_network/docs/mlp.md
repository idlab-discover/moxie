# Dense multilayer perceptrons

```mojo
from moxie.neural_network import MLPClassifier, MLPRegressor
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

var model = MLPClassifier(
    hidden_layer_sizes=[10, 10], solver="lbfgs", alpha=0.1, random_state=1,
)
var pipeline = make_pipeline(StandardScaler(), model^)
_ = pipeline.fit(X, y)
var probabilities = pipeline.predict_proba(X)
```

Both estimators implement ordinary fit with L-BFGS, SGD or Adam. SGD supports
constant, invscaling and adaptive learning rates. The regressor accepts
`loss="squared_error"` or `loss="poisson"`. It requires finite nonnegative targets
for Poisson, whose objective is undefined for negative targets. It returns
a vector for one output and a matrix for multiple outputs. Its score is R²
with uniform output averaging and Float64 reductions. The classifier supports
one or more distinct classes in a vector or single-column matrix. Labels can
be integer, Boolean, or integral Float32 or Float64 values. Select their type
with the second compile-time argument, independently of the feature dtype.
For example, use `MLPClassifier[DType.float32, DType.float64]` for Float32
features and Float64 labels.
It orders `classes_()` in ascending order, predicts the original label dtype,
and scores weighted or unweighted accuracy. Its binary probability result has
two columns, including the one-class case supported by scikit-learn.
Multiclass probability columns follow the learned class order.
The classifier implements `ClassifierClasses`. Both `get_classes()` and
`classes_()` return an owned array in the declared label dtype and raise
before fit. Use `pipe.classes_()` to read the same labels through a fitted
pipeline ending in the classifier.

For multilabel classification, pass a dense zero-one indicator matrix with
at least two columns in the declared label dtype. Each column represents a
label, and `classes_()` returns the column indices in order. All columns remain
part of the class domain even when a batch has no positive entries for a label. Each column
uses a logistic output. `predict_proba` returns the independent positive
class probabilities, and `predict_log_proba` returns their logs. `predict`
returns an indicator matrix in `label_dtype`, using a strict threshold of 0.5.
`score` uses subset accuracy, so a row counts as correct only when every
indicator agrees. A single-column target uses the single-label contract.
The native interface uses the declared label dtype for both indicator
predictions and column indices. A Boolean specialization therefore supports
two indicator columns and returns Boolean predictions and indices
`[False, True]`. scikit-learn returns integer arrays for both in this case.
Use an integer or floating label specialization for wider targets. With
floating indicator matrices Moxie also returns predictions and column indices
in the declared floating dtype, while scikit-learn returns integers.
Binary and multilabel classifiers keep encoded indicators in the feature
dtype for native backpropagation. When
training in Float32, they reproduce scikit-learn's Boolean-target loss,
which combines Float32 positive-label terms with Float64 complement terms
and reduces the weighted loss in Float64. Gradients still use Float32.

Use `MLPClassifier[dtype, label_dtype]` or `MLPRegressor[dtype]` to specialize
the input dtype. Defaults are Float64 features and Int64 classifier labels.
Features are finite rank-2 NuMojo arrays. Regression targets and sample weights
use the feature dtype. Integer classifier targets must be representable in
Int64 for the shared encoder. Float32 and Float64 class values must be finite,
integral and in the Int64 range. Their encoding preserves the original floating
precision. The same class-label contract applies to `partial_fit` and `score`.
All three solvers and prediction accept valid strided views. L-BFGS compacts
strided features before widening for prediction because NuMojo's `astype`
assumes contiguous storage.

The typed predictor returns regressions and probabilities in the compile-time
feature dtype. With Float32 inputs, scikit-learn returns Float64 for L-BFGS
because it retains double-precision coefficients. Moxie also retains
double-precision coefficients and uses them for L-BFGS inference, then rounds
the default result to Float32. Use `predict[DType.float64](X)` for regression
or `predict_proba[DType.float64](X)` and `predict_log_proba[DType.float64](X)`
for probabilities to retain L-BFGS output precision.
The classifier forms the binary probability complement and takes logarithms
in the fitted parameter dtype before casting to the requested result dtype.
A Float64 L-BFGS probability that rounds to zero in Float32 can still produce
a finite Float32 log probability. With Float32 SGD and Adam, requesting
Float64 widens the completed Float32 probabilities or log probabilities.
Class selection uses the native solver precision before rounding. SGD and Adam
coefficients retain the input dtype.
MLPRegressor's public `score` raises a Mojo `Error` with a `ValueError` prefix
if a prediction is nonfinite. For example, a Poisson prediction can overflow
even for finite features. Early stopping records a NaN validation score for
such an epoch, and that epoch cannot replace the best checkpoint.

- `hidden_layer_sizes` is a `List[Int]`. An empty list selects a network with no
  hidden layer. `batch_size=None` means automatic batch sizing.
  `n_iter_no_change=None` corresponds to infinite patience.
- `fit(X, y, sample_weight=weights)` borrows a weight vector. Training requires
  a finite, nonzero weight sum in the weight dtype. Without an integer
  seed, use `fit(X, y, rng)` or its weighted overload with an explicit mutable
  `RandomState`. A seeded ordinary fit starts a new stream for each call.
- `get_params()` returns an owned `MLPParams` record. Pass an edited record to
  `set_params(params)`, or update individual constructor settings with keywords
  such as `set_params(alpha=0.01, max_iter=50)`. Named updates preserve omitted
  settings and existing learned state. Fit validates the new configuration.
  Fit and set_params return a mutable borrow of the estimator. `clone` copies
  configuration and starts unfitted. A fitted `copy()` owns independent buffers.
- Named updates for `batch_size`, `random_state` and `n_iter_no_change` use a
  nested optional. Pass `Optional[Int](value)` to assign a value, and
  `Optional[Int]()` to clear it. Omitting the keyword keeps the existing value.
- Learned state is read through `n_features_in_()`, `n_iter_()`, `t_()`,
  `n_layers_()`, `n_outputs_()`, `out_activation_()`, `loss_()`,
  `best_loss_()`, `loss_curve_()`, `validation_scores_()`,
  `best_validation_score_()`, and the classifier's `classes_()`.
  Obtain coefficient and intercept snapshots through `coefs_()` and
  `intercepts_()`. Both default to the feature dtype. To read an L-BFGS model
  with Float32 features, use `coefs_[DType.float64]()` and
  `intercepts_[DType.float64]()`. `parameter_dtype()` reports the fitted dtype.
  A model trained only with L-BFGS returns `None` for both loss-history getters.
- Each successful fit replaces `fit_warnings` with native records, including
  convergence warnings and stochastic batch-size clipping. A failed fit leaves
  the previous fitted state and warnings available. A one-column label matrix
  is accepted without Python's conversion warning. Stochastic verbose output
  prints the iteration and loss using Mojo's numeric formatter.

Stochastic training weights each batch loss by its row count when computing
the epoch loss. For Float32 models with automatic batch sizing, the epoch
reduction and training-loss patience comparison use Float32 when the batch
loss does. Explicit batch sizes promote the epoch reduction to Float64,
matching scikit-learn's integer scalar promotion. When batch sizing changes
on a warm refit, subtracting the tolerance uses the dtype of the stored best
loss. Binary and multilabel classification use Float64 Boolean-target
cross-entropy. The public loss getters return Float64.

## Warm-start refitting

With `warm_start=True`, `fit` starts from the fitted coefficients and
intercepts. It requires the same feature width, hidden-layer sizes, output
shape and output activation. The classifier also requires the same class
domain. Set `warm_start=False` to start a fresh fit when changing those
boundaries.

Each stochastic warm fit creates a fresh optimizer with the current settings,
keeps the loss history and stopping state, and continues `t_()`.
`n_iter_()` reports iterations from the current call. Integer seeds are
reapplied per call, and an explicit RNG skips initialization draws on warm
fits. A warm L-BFGS refit from L-BFGS state starts from the retained
Float64 parameters. Float32 features, targets and weights are converted once
for Float64 evaluation. The data loss uses the Float64 weight sum, and
gradient and L2 normalization use the original Float32 weight sum.
When switching from L-BFGS to SGD or Adam, coefficients convert to the feature
dtype. Moxie initializes stochastic history if this is the first stochastic
fit, where pinned scikit-learn requires history from a prior stochastic fit.

## Validation-set early stopping

Set `early_stopping=True` with SGD or Adam. The validation set takes
`ceil(validation_fraction * n_samples)` rows from the same RNG stream used for
initialization and minibatch shuffling. One-output classifiers stratify by
class. Multiclass and multilabel classifiers and regressors use an
unstratified split. Sample weights follow their rows and apply to both the
training objective and the validation score. The split requires at least two
validation rows.

After each epoch, the trainer records the held-out accuracy or R². Patience
uses `tol` and `n_iter_no_change`, including the adaptive SGD rate reduction.
The returned model restores the coefficients and intercepts from the highest
validation score. `validation_scores_()` returns an independent history
snapshot, `best_validation_score_()` returns the highest score, and
`best_loss_()` returns `None`. The loss curve and `loss_()` still describe
training loss, and `t_()` counts training rows only. Fresh fits without a
validation split return `None` for the validation getters. L-BFGS ignores
`early_stopping`.

Stochastic warm starts in the same stopping mode continue its history and
patience. Moxie keeps the best checkpoint independently owned across warm
fits. In pinned scikit-learn, a warm refit can modify the previous checkpoint
in place after it has been restored. Changing stopping modes on a stochastic
warm start begins a new stopping record for that mode and retains the loss
curve and sample counter. The pinned Python implementation can raise when the
previous mode initialized different history attributes.

## Incremental training

`partial_fit` performs one pass over the supplied batch with SGD or Adam.
It retains parameters, optimizer buffers and training history between calls,
including when the first update follows an ordinary stochastic fit. `n_iter_()`
is one after each successful update. `t_()` counts all training rows seen and
`loss_curve_()` gains one entry per update. The optimizer keeps the settings
used to create it. A fresh ordinary fit starts a new optimizer and history.

When updating an unfitted classifier, pass the full class domain as a
nonempty rank-1 array of the label dtype. The method sorts and deduplicates it.
Later single-label batches may contain a subset of those classes. If supplied
again, the class domain must match. When `warm_start=True`, each single-label
incremental batch must contain the full class domain, as in scikit-learn.

For multilabel `partial_fit`, the first class domain must contain the indicator
column indices, `0` through `n_outputs - 1`. The pinned scikit-learn requires
the argument on the first call and derives the domain from the matrix.
Moxie also checks that the supplied values agree with that domain. Every
incremental or warm-start batch retains the same indicator width and target kind.

```mojo
var classifier = MLPClassifier(solver="sgd", random_state=42)
_ = classifier.partial_fit(X_first, y_first, classes=all_classes)
_ = classifier.partial_fit(X_next, y_next, sample_weight=weights_next)
```

Both estimators support keyword `sample_weight`, an explicit mutable
`RandomState` as the third argument, and fluent mutation through
`MLPClassifierAPI` and `MLPRegressorAPI`. Integer seeds are reapplied on each
call. An explicit RNG advances as training draws from it, including if a
later minibatch raises. Failed updates preserve learned state and fit warnings.

For routed updates, both estimators accept
`set_partial_fit_request(sample_weight=True)` or a string alias. The classifier
also accepts a `classes` request through the same setter. For example, set
`classes="batch_classes"` and `sample_weight="batch_weights"` on a classifier
before passing it to `MultiOutputClassifier`. In the parent's first
`partial_fit`, pass `classes_metadata={"batch_classes": domains}` and
`metadata={"batch_weights": weights}`. Here `domains` is a list with one
class vector per output, and every child receives the same weight vector.
The native parent uses typed dictionaries and accepts Float64 weight vectors,
which it converts to the component's weight dtype when needed. The Python
parent also accepts per-output domains through its direct `classes` argument.
Requests default to `None`, which rejects supplied standard keys in routed
calls. Use `False` to decline a key. Omitting a setter keyword keeps its
previous request. Parent estimators can inspect independent snapshots
through `get_partial_fit_request()` and the classifier's
`get_partial_fit_classes_request()`. Cloning preserves the requests and
starts with unfitted training state.

Mojo exposes the method through the incremental traits for every constructor
configuration. Calling it with L-BFGS, L-BFGS fitted state or
`early_stopping=True` raises `ValueError`. The pinned Python regressor can
perform a full L-BFGS solve through its `partial_fit` method. The native
incremental contract limits every successful call to one stochastic epoch.
Continuing a fit requires the same input width, hidden topology, output shape
and output activation. Start a fresh ordinary fit to change these boundaries.

Ordinary supervised, weighted and probability traits remain available for
typed pipelines and dense CV.

## Sample-weight routing

Both estimators expose independent fit and score requests. Use
`set_fit_request(sample_weight="training_weight")` and
`set_score_request(sample_weight="evaluation_weight")` on the estimator.
Pass each key in the pipeline's `metadata` dictionary for the corresponding
call. Use `True` to request the standard `sample_weight` key or `False` to
decline it. The default is `None`, which rejects supplied standard weights
in routed calls. Direct estimator calls accept `sample_weight` independently
of the requests.

`get_metadata_routing()` returns an owned `FitScoreMetadataRequest` with
`fit` and `score` fields. Cloning preserves these requests and starts with
unfitted state. Native pipelines accept an explicit typed metadata dictionary
in place of scikit-learn's metadata-routing configuration context and
extra keyword arguments.
