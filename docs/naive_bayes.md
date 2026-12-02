# Naive Bayes (`moxie.naive_bayes`, mirrors `sklearn.naive_bayes`)

`moxie.naive_bayes` implements all five scikit-learn Naive Bayes classifiers
in pure Mojo for dense CPU data. Features may be NuMojo `NDArray`s of dtype
`bool`, signed/unsigned 8–64-bit integer, `float32` or `float64` (strided and
offset views allowed), rectangular `List[List[Float64]]`, or a numeric
`moxie.compose.ColumnTable`. Labels use a compile-time class domain (default
`List[Int]`). Sparse input is not supported.

## Public API

| Name | Status | Key notes |
| --- | --- | --- |
| `GaussianNB` | implemented | `priors=None`, `var_smoothing=1e-9`. Compile-time `dtype` (Float32/Float64, default Float64) fixes statistics and probability dtype. |
| `MultinomialNB` | implemented (dense) | `alpha=1.0`, `force_alpha=True`, `fit_prior=True`, `class_prior=None`; vector alpha via `alpha_values`. |
| `ComplementNB` | implemented (dense) | Multinomial parameters plus `norm=False`. |
| `BernoulliNB` | implemented (dense) | Adds `binarize=0.0` (strict `>`; `None` passes values through); vector alpha via `alpha_values`. |
| `CategoricalNB` | implemented (dense) | Scalar `alpha` only (as sklearn); `min_categories` scalar or per-feature `min_categories_values`. |

All five provide `fit`, `partial_fit`, `predict`, `predict_proba`,
`predict_log_proba`, `predict_joint_log_proba`, `score`, `get_params`,
`set_params`, `set_fit_request`, `set_partial_fit_request`,
`set_score_request`, `get_metadata_routing`, and the learned attributes
`classes_`, `class_count_`, `n_features_in_`, `feature_names_in_`, plus their
model-specific statistics (`theta_`, `var_`, `epsilon_`, `class_prior_`;
`feature_count_`, `feature_log_prob_`, `class_log_prior_`, `feature_all_`;
`category_count_`, `n_categories_`).

Native helper exports: `GaussianNBParams`, `MultinomialNBParams`,
`ComplementNBParams`, `BernoulliNBParams`, `CategoricalNBParams`, the label
domains `IntListDomain`, `NumericDomain[dtype]`, `StringDomain`, and the traits
`NaiveBayesClassifier` and `NaiveBayesMetadataRequestProvider`. Experimental
persistence schemas live in `moxie.naive_bayes_serialization`
(`GaussianNBSchema`, `MultinomialNBSchema`, `ComplementNBSchema`,
`BernoulliNBSchema`, `CategoricalNBSchema`).

## Usage

```mojo
import numojo as nm
from numojo import Shape, Item
from moxie.naive_bayes import BernoulliNB

var X = nm.zeros[DType.float32](Shape(2, 2))
X[Item(0, 0)] = 1.0
X[Item(1, 1)] = 1.0
var smoothing = nm.zeros[DType.float64](Shape(2))
smoothing[Item(0)] = 0.25
smoothing[Item(1)] = 2.0
var model = BernoulliNB(alpha_values=smoothing^)
model.fit(X, List[Int]([1, 2]))
var probabilities = model.predict_proba(X)   # Float64 NDArray (2, 2)
```

```mojo
from moxie.naive_bayes import GaussianNB, StringDomain
from moxie.utils.multiclass import StringTarget
from moxie.naive_bayes_serialization import GaussianNBSchema
from moxie.serialization import load_model, save_model

var model = GaussianNB[StringDomain, dtype=DType.float32]()
model.fit(X, StringTarget(["cat", "dog", "cat", "dog"]))
var predictions = model.predict(X)            # StringTarget
save_model[GaussianNBSchema[StringDomain, DType.float32]](model, "gnb.moxie")
```

## Differences from scikit-learn

- Labels are a compile-time domain, not inferred at fit:
  `IntListDomain` (default, `List[Int]`), `NumericDomain[dtype]` (Bool and all
  8–64-bit integer dtypes, or integral Float32/Float64; preserves UInt64
  identity above the Int64 range), or `StringDomain` (`StringTarget`,
  UTF-8 lexicographic order). Use `ModelName[]` in type annotations.
  Targets may be vectors or single-column arrays; outputs are vectors.
- GaussianNB arithmetic dtype is fixed at compile time; a default Float64
  model widens Float32 input instead of switching to Float32 statistics like
  sklearn. Select `GaussianNB[dtype=DType.float32]` for Float32 behaviour.
- Discrete models accumulate counts and return probabilities in Float64 for
  every feature dtype; their `dtype` parameter only sets the trait input type
  (e.g. to follow a Float32 transformer in a Pipeline).
- Array-valued `alpha` is the separate keyword `alpha_values` (owned Float64
  NDArray, overrides scalar `alpha`; a scalar update clears it). Array
  `min_categories` is `min_categories_values: List[Int]` (singleton broadcasts;
  zero/negative entries fall back to the observed size).
- BernoulliNB vector alpha smooths each feature with its own denominator,
  deliberately correcting a broadcasting bug in the pinned sklearn code.
- List features return nested-List probabilities; array and table inputs return
  NDArrays. `fit`/`partial_fit` also accept a Float64 scalar weight broadcast
  to every row; `score` takes `List[Float64]` weights.
- Named `set_params` updates use nested `Optional` (outer `None` = unchanged,
  inner `None` = clear); editing the typed `Params` record is simpler.
  `fit`, `partial_fit` and `set_params` return a mutable borrow.
  `clone(model)` is unfitted; `model.copy()` keeps fitted state.
- Alpha-floor `UserWarning`s from `force_alpha=False` are recorded in
  `fit_warnings`; NumPy runtime warnings are not emitted.
- `feature_names_in_` is `Optional[List[String]]`, set from named
  `ColumnTable` input; mixed named/unnamed calls validate positionally with no
  warning.
- Metadata requests are typed native states (unset/True/False/alias); Python's
  global routing switch and dynamic routing objects are absent.

## Known gaps and numerical limits

- No sparse (CSR/CSC) input for any model and no silent densification;
  no multi-output targets.
- Explicit nonfinite discrete priors are rejected, whereas sklearn logs them.
  Finite negative priors produce NaN log priors as in sklearn.
- Gaussian priors must be finite, nonnegative and sum to one. Weights must be
  finite with at least one nonzero entry per batch; signed weights are
  accepted and can yield negative counts/variances or nonfinite probabilities.
- Unknown labels in discrete `partial_fit` follow sklearn's encoding fallbacks;
  GaussianNB rejects unseen training labels.
- Large integer features round when widened to Float64. Float16, BFloat16 and
  complex features are unsupported.
- Agreement with sklearn is within `1e-7 * (1 + |expected|)` in Float64 and
  `3e-5` for Float32 Gaussian arithmetic; near-tied predictions at extreme
  scales may differ. See [numerics](numerics.md).
- No Python bindings, pandas output, Array API dispatch or dynamic tags.

## Composition

- Works as a Pipeline final step: `make_pipeline(StandardScaler(), GaussianNB())`
  (match the scaler and classifier dtypes for Float32).
- Calibrate with `moxie.calibration.adapt_classifier`, `make_numeric_calibrator`
  (native numeric labels) or `CalibratedStringClassifierCV` (`StringDomain`);
  see [calibration](calibration.md).
- Text classification pipelines take `moxie.feature_extraction.text`
  vectorizers as prefixes; the default `CountVectorizer` emits Int64, so
  specialize the classifier dtype to match. See
  [feature extraction](feature_extraction.md).
- Persistence uses the shared [serialization](serialization.md) API with the
  schema matching the model's domain and dtype; archives restore fitted and
  unfitted state and allow `partial_fit` to resume.

## Internal structure

Estimators are in `src/moxie/_nb_gaussian.mojo`, `_nb_counts.mojo`
(Multinomial, Complement), `_nb_bernoulli.mojo` and `_nb_categorical.mojo`;
shared validation, label domains and normalization in
`_naive_bayes_common.mojo` and `_naive_bayes_dense.mojo`; the public facade is
`src/moxie/naive_bayes.mojo`.

## Notebooks

- [plot_calibration_curve.ipynb](../notebooks/naive_bayes/plot_calibration_curve.ipynb)
- [plot_learning_curve.ipynb](../notebooks/naive_bayes/plot_learning_curve.ipynb)
- [plot_out_of_core_classification.ipynb](../notebooks/naive_bayes/plot_out_of_core_classification.ipynb)
