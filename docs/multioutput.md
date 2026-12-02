# Multioutput meta-estimators (`moxie.multioutput`, mirrors `sklearn.multioutput`)

`MultiOutputRegressor`, `MultiOutputClassifier`, `RegressorChain` and
`ClassifierChain` are implemented as pure-Mojo wrappers around a
caller-supplied component that implements `SupervisedEstimator` and
`Predictor`; optional methods (weights, `partial_fit`, probabilities,
decisions) appear only when the component has the matching trait. X is a
nonempty rank-2 NuMojo `NDArray[dtype]` (Float32 or Float64, compile-time) or
a numeric `ColumnTable`; Y is a rank-2 matrix `(samples, outputs)`, including a
single column. Type parameters are `[Component, dtype, label]`: regression
targets default to `dtype`, classification labels to Int64.
`MultiOutputClassifier` and `ClassifierChain` also accept UTF-8 labels with
`string_labels=True` (`StringTarget`). Production components exercised
include Ridge, RidgeClassifier, LogisticRegression, GaussianNB, LDA, SVC,
decision trees, random forests, KNN, Dummy and MLPRegressor.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `MultiOutputRegressor` | implemented (dense) | `estimator`, `n_jobs=None`. `partial_fit` when the component is incremental. |
| `MultiOutputClassifier` | implemented (dense) | `estimator`, `n_jobs=None`. `predict_proba` returns one Float64 matrix per output. |
| `RegressorChain` | implemented (dense) | `order`, `cv`, `random_state`, `verbose`; `random_order=True` replaces `order="random"`. |
| `ClassifierChain` | implemented (dense) | Same plus `chain_method` (string or preference list); `predict_proba`, `predict_log_proba`, `decision_function` for one response column per link. |

Learned: `estimators_`, `n_features_in_`, `feature_names_in_` (Optional),
`classes_` (classifiers), `order_` and `fit_warnings` (chains),
`chain_method_` (ClassifierChain). Native additions: `IndependentParams`,
`ChainParams`, `ChainCV` (`Variant[None, Int, KFold, StratifiedKFold,
ChainFolds]`), `ChainFolds`, `ChainSplitter` (trait), `ChainMethod`
(`Variant[String, List[String]]`), `ChainResponses` provider trait, and
capability traits `MultiOutputRegressorAPI`, `MultiOutputClassifierAPI`,
`MultiOutputProbability`.

## Usage

```mojo
import numojo as nm
from moxie.dummy import DummyRegressor
from moxie.multioutput import MultiOutputRegressor, RegressorChain

var X = nm.zeros[DType.float64](nm.Shape(3, 1))
var y = nm.zeros[DType.float64](nm.Shape(3, 2))
var model = MultiOutputRegressor(DummyRegressor())
var prediction = model.fit(X, y).predict(X)
var weights = nm.ones[DType.float64](nm.Shape(3))
_ = model.fit(X, y, sample_weight=weights)
var chain = RegressorChain(DummyRegressor(), random_order=True, random_state=7)
var chained = chain.fit(X, y).predict(X)
```

## Differences from scikit-learn

- `fit`, `partial_fit` and `set_params` return a mutable borrow. A failed
  ordinary fit keeps the previous model; a failed later `partial_fit` can leave
  some components updated (a failed first update leaves the wrapper unfitted).
- `get_params` returns `IndependentParams` / `ChainParams` holding the
  component's typed record; edit nested configuration there (no
  `estimator__param` keys). `clone` recurses into the component.
- `n_jobs` (independent wrappers) runs native MAX CPU workers for `fit` and
  `partial_fit`, capped by the output count; negative values count back from
  logical cores; `0` raises in fit, update, predict and score. Inference is
  serial.
- Chain order: natural, explicit `List[Int]`, or `random_order=True` with an
  integer seed, the shared default stream, or a mutable `RandomState` borrowed
  at fit.
- Chain `cv`: `None` (teacher forcing), integer, `KFold`, `StratifiedKFold`,
  fixed `ChainFolds` or a typed `ChainSplitter`; per-fit overrides and a
  `ChainResponses` provider exist on specific overloads. Classifier CV
  stratifies eligible targets and aligns missing classes; warnings go to
  `fit_warnings`. Out-of-fold clones fit unweighted. Native CV target dtypes:
  Bool, Int32, Int64, Float32, Float64. Grouped CV needs precomputed folds or
  a custom splitter.
- Chains use one augmentation dtype throughout (`feature_dtype`, default the
  input dtype). Set `feature_dtype=DType.float64` with Float32 input to mimic
  sklearn's Float64 buffers.
- `ClassifierChain.predict` returns typed labels, not sklearn's Float64 chain
  buffer. Wrapper probabilities, log probabilities and decisions are Float64;
  `MultiOutputClassifier` widens Float32 component probabilities, where sklearn
  keeps the component dtype. Binary chain probability responses use the last
  fitted class column.
- Sample weights are Float64 and are narrowed for Float32-weight components.
  `fit_params=` / `partial_fit_params=` take a component-defined record instead
  of `**kwargs`; `metadata=` routes typed weight requests configured on the
  component; `MultiOutputClassifier` can route `classes` through
  `classes_metadata=`.
- First `MultiOutputClassifier.partial_fit` needs one complete class vector per
  output (`List[NDArray[label]]` or `List[List[String]]`).
- `ColumnTable` input records `feature_names_in_` and checks exact order on
  named calls; array calls are positional without warnings.
- `MultiOutputClassifier.score` rejects sample weights; regressors and
  `ClassifierChain` accept them.
- `get_tags` reports 2D input, required multioutput targets and
  `_skip_test=True` for classifiers.

## Known gaps and numerical limits

- No sparse input or sparse capability propagation.
- No wrapper-level `set_fit_request` / `set_partial_fit_request` /
  `set_score_request` and no generic score routing; requests are configured on
  the component.
- Multiclass matrix responses (decisions/probabilities with more than one
  column per link) cannot feed a classifier chain; single-class probability
  inference is rejected.
- `cv="prefit"` is not ported (it does not work in the pinned sklearn either).
- `RegressorChain` keeps legacy `classes_`, a predict-only method field and an
  unused `n_jobs` field (rejects zero) with no sklearn counterpart.
- Python object labels, warning filters for score-time warnings, pickle and
  arbitrary routing graphs are not supported.

## Persistence

`MultiOutputRegressorSchema`, `MultiOutputClassifierSchema`,
`RegressorChainSchema` and `ClassifierChainSchema` in
`moxie.multioutput_serialization`, used with `save_model` / `load_model` (see
[serialization](serialization.md)). Pass the component type and its schema,
e.g. `MultiOutputRegressorSchema[DummyRegressor[], DummyRegressorSchema[]]`;
add `string_labels=True` for UTF-8 classifiers, and `Splitter=` /
`cv_schema=` for a custom chain splitter. Chain schemas take
`[E, Component, dtype, label, feature_dtype]`. Fitted and unfitted models load
without refitting; per-fit overrides and warning records are not stored.

## Notebooks

- [plot_classifier_chain_yeast.ipynb](../notebooks/multioutput/plot_classifier_chain_yeast.ipynb)
- [plot_random_forest_regression_multioutput.ipynb](../notebooks/multioutput/plot_random_forest_regression_multioutput.ipynb)
