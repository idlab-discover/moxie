# Neural networks (`moxie.neural_network`, mirrors `sklearn.neural_network`)

`BernoulliRBM`, `MLPClassifier` and `MLPRegressor` are implemented for dense,
finite rank-two CPU NuMojo `NDArray` features of `DType.float32` or
`DType.float64` (default Float64; strided views accepted). The MLPs train with
L-BFGS, SGD or Adam, support sample weights, warm starts, validation-set early
stopping and one-epoch `partial_fit` (SGD/Adam). The classifier handles binary,
multiclass and multilabel (indicator) targets; the regressor handles single
and multiple outputs with squared-error or Poisson loss. Sparse input is not
supported.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `BernoulliRBM` | implemented | `n_components=256`, `learning_rate=0.1`, `batch_size=10`, `n_iter=10`, `verbose=0`, `random_state=None`. `fit`, `partial_fit`, `transform`, `fit_transform`, `gibbs`, `score_samples`, `get_feature_names_out`. No `set_output`, `get_metadata_routing` or `feature_names_in_`. Native persistence schema. |
| `MLPClassifier` | implemented | `MLPClassifier[dtype, label_dtype]` (default Int64 labels; integer, Bool or integral Float32/Float64 labels). All sklearn constructor parameters with sklearn defaults. `predict`, `predict_proba`, `predict_log_proba`, accuracy `score`, `partial_fit` with `classes`. String labels not supported. No persistence. |
| `MLPRegressor` | implemented | `loss="squared_error"` or `"poisson"`, single/multi-output, R² `score`. No persistence. |

Mojo-only exports: `MLPParams` (typed configuration record for both MLPs),
`MLPClassifierAPI`, `MLPRegressorAPI` and `RBMTransformer` (capability
traits), and `BernoulliRBMSchema` in `moxie.neural_network.rbm_serialization`.

## Usage

```mojo
from moxie.neural_network import MLPClassifier
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

var model = MLPClassifier(
    hidden_layer_sizes=[10, 10], solver="lbfgs", alpha=0.1, random_state=1,
)
var pipeline = make_pipeline(StandardScaler(), model^)
_ = pipeline.fit(X, y)
var probabilities = pipeline.predict_proba(X)
```

```mojo
var classifier = MLPClassifier(solver="sgd", random_state=42)
_ = classifier.partial_fit(X_first, y_first, classes=all_classes)
_ = classifier.partial_fit(X_next, y_next, sample_weight=weights_next)
```

RBM persistence (see [serialization](serialization.md)):

```mojo
from moxie.neural_network.rbm_serialization import BernoulliRBMSchema
from moxie.serialization import save_model, load_model

save_model[BernoulliRBMSchema[DType.float32]](model, "rbm.moxie")
var restored = load_model[BernoulliRBMSchema[DType.float32]]("rbm.moxie")
```

## Differences from scikit-learn

- `fit`, `partial_fit` and `set_params` mutate in place and return a mutable
  borrow. `get_params()` returns a typed record (`MLPParams`, `RBMParams`);
  keyword updates keep omitted settings. Nullable settings (`batch_size`,
  `random_state`, `n_iter_no_change`) use nested optionals:
  `Optional[Int](v)` sets, `Optional[Int]()` clears. `clone` copies
  configuration only. See [interfaces](interfaces.md).
- `hidden_layer_sizes` is a `List[Int]` (`[100]` default; empty list = no
  hidden layer). `batch_size=None` means `"auto"`; `n_iter_no_change=None`
  means infinite patience.
- Randomness: an integer `random_state` restarts the stream on each `fit`.
  With `random_state=None` you must pass an explicit mutable `RandomState`
  (e.g. `fit(X, y, rng)`); calls without a seed or context raise rather than
  invent a stream. The RBM keeps an owned advancing stream for `gibbs` and
  `partial_fit`.
- MLP learned attributes are getter methods (`coefs_()`, `intercepts_()`,
  `loss_()`, `loss_curve_()`, `best_loss_()`, `validation_scores_()`,
  `best_validation_score_()`, `n_iter_()`, `t_()`, `n_layers_()`,
  `n_outputs_()`, `out_activation_()`, `classes_()`); unavailable histories are
  `None`. RBM learned arrays are public fields, empty before fit.
- Output dtypes: predictions, probabilities and coefficients default to the
  feature dtype. L-BFGS keeps Float64 parameters internally (as sklearn does);
  with Float32 features use `predict[DType.float64]`,
  `predict_proba[DType.float64]` or `coefs_[DType.float64]()` to read
  unrounded values. Classifier predictions keep the declared label dtype,
  including multilabel indicators and their column indices (sklearn returns
  integers there; a Bool specialization is limited to two indicator columns).
- Warnings go to the `fit_warnings` list of native records (convergence,
  batch-size clipping) instead of Python warnings. Verbose output uses Mojo
  number formatting; L-BFGS does not reproduce SciPy's display.
- `partial_fit` exists for every configuration but raises `ValueError` for
  L-BFGS and for `early_stopping=True`; it always runs exactly one stochastic
  epoch (sklearn's regressor can run a full L-BFGS solve). Multilabel first
  calls must pass `classes` equal to the column indices.
- Warm starts keep an independently owned best checkpoint, and switching
  from L-BFGS to SGD/Adam or between stopping modes starts a fresh history
  where sklearn may raise.
- Metadata routing is typed: `set_fit_request`, `set_score_request` and
  `set_partial_fit_request` (`sample_weight`, plus `classes` for the
  classifier) take `True`, `False` or an alias; parents pass
  `metadata={"alias": weights}`. `get_metadata_routing()` returns a
  `FitScoreMetadataRequest`.
- RBM: Float32 `partial_fit` requires a prior ordinary `fit` on the Float32
  model (start incrementally with the default Float64 model, which accepts
  Float32 batches). `components_` uses C layout instead of F layout. `gibbs`
  takes `X` instead of `v`. RBM works in `Pipeline`, `FeatureUnion` and
  `ColumnTransformer`.
- Not provided: `feature_names_in_`, `set_output` (RBM), pandas/Polars
  output, Python reflection, heterogeneous parameter dictionaries. Errors are
  Mojo `Error`s with `ValueError:` / `NotFittedError:` prefixes.

## Known gaps and numerical limits

- No sparse input for any estimator, and no implicit densification.
- No MLP persistence (solver and optimizer state schemas are missing).
- Classifier labels must be representable in Int64; string labels need an
  encoder first.
- Full-budget L-BFGS fits can diverge from sklearn after many line searches
  (e.g. 10 of 15 panels in the alpha gallery differ at the final iteration,
  one by a test label), even though early checkpoints and fixed-parameter
  objectives match closely. Bounded fixtures agree to about 1e-14 relative
  (Float64); large or ill-conditioned problems are not verified.
- `MLPRegressor.score` raises if a prediction is nonfinite (e.g. Poisson
  overflow); early stopping records NaN for such an epoch.
- Early stopping needs at least two validation rows; stratification applies to
  single-output classifiers only.

## Internal structure

Public wrappers are in `families/neural_network/src/moxie/neural_network/`
(`_api.mojo`, `_mlp_model.mojo`, `_base.mojo`). The training engine
(forward pass, loss/gradient, packing, L-BFGS and SGD/Adam trainers) is in
`families/neural_network/shared/mlp_engine/src/moxie/neural_network/`
(`_mlp_engine.mojo`, `_mlp_lbfgs.mojo`, `_mlp_stochastic.mojo`). The RBM and
its schema are in `families/neural_network/algorithms/rbm/src/moxie/neural_network/`.

## Notebooks

- [plot_mlp_alpha.ipynb](../notebooks/neural_network/plot_mlp_alpha.ipynb)
- [plot_mlp_training_curves.ipynb](../notebooks/neural_network/plot_mlp_training_curves.ipynb)
- [plot_rbm_logistic_classification.ipynb](../notebooks/neural_network/plot_rbm_logistic_classification.ipynb)
