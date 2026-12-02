# Dummy estimators (`moxie.dummy`, mirrors `sklearn.dummy`)

`DummyClassifier` and `DummyRegressor` are implemented for dense inputs and
dense targets, with every strategy, sample weights, multioutput targets,
seeded sampling, scoring, clone and native persistence. Features are NuMojo
`NDArray[dtype]` with a compile-time `dtype` of `DType.float32` or
`DType.float64` (default). Only the sample dimension of X is used, so
prediction does not check feature width. Both names are also exported from
`moxie`.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `DummyClassifier` | implemented | `prior`, `most_frequent`, `uniform`, `stratified`, `constant`; dense targets only; `score` is partial (see gaps). |
| `DummyRegressor` | implemented | `mean`, `median`, `quantile`, `constant`; `predict(X, return_std=...)` returns a typed record. |

Native additions: `Label` (tagged int / Float64 / string class label),
`DummyRegressorPrediction[dtype]`, typed `Params` records, `get_classes()`,
and the persistence schemas below.

## Usage

```mojo
from moxie import DummyClassifier, DummyRegressor
from moxie.dummy import Label
from numojo import Shape, Item
import numojo as nm

var X = nm.zeros[DType.float64](Shape(4, 2))
var target = nm.zeros[DType.float64](Shape(4))
for i in range(4):
    target[Item(i)] = Float64(i + 1)
var regressor = DummyRegressor()
var result = regressor.set_params(strategy=String("mean")).fit(
    X, target
).predict(X, return_std=True)
print(result.prediction.item(0), result.std.value().item(0))

var labels: List[Label] = [Label("cat"), Label("dog"), Label("cat"), Label("cat")]
var classifier = DummyClassifier(strategy="prior")
_ = classifier.fit(X, labels)
print(classifier.predict(X)[0].text, classifier.predict_proba(X).item(0, 0))
```

## Differences from scikit-learn

- Class labels are `Label` values (`kind` 0/1/2 selects `integer`, `number`
  or `text`). Each target column must use one label kind; integers stay exact
  beyond Float64 range. Booleans are integer 0/1. A constant must use the same
  kind as its column: `Label(Float64(1.0))` does not match integer label `1`.
- Output layout is chosen at compile time. `DummyClassifier()` is
  single-output (`List[Label]` predictions, one probability matrix);
  `DummyClassifier[multioutput=True]()` returns sample-major
  `List[List[Label]]` and per-output lists of classes, priors and
  probabilities, even for one target column. Clone keeps the specialization.
- Classifier priors/probabilities and regressor standard deviations are always
  Float64; regressor constants and predictions use `dtype`. Integer regression
  targets must be converted explicitly.
- `predict(X, return_std=flag)` returns `DummyRegressorPrediction` with
  `prediction` and an optional same-shaped zero `std`, instead of a tuple.
- An empty `Optional[NDArray[dtype]]` stands for `X=None` in `fit` (regressor)
  and `score`.
- `random_state`: an integer seed creates a fresh MT19937 stream per call
  (sklearn's reset behavior). `None` uses Moxie's shared process stream
  (independent of NumPy's), held under an exclusive lease; nested or concurrent
  use raises. `predict`, `predict_proba`, `predict_log_proba` and `score` also
  take an explicit mutable `RandomState` for an advancing caller-owned stream.
- A regressor `constant` whose length differs from the output count raises in
  `fit` (sklearn defers to `predict`); previous fitted state is kept.
- Weighted quantiles take the first sorted observation whose cumulative weight
  reaches the fraction, so the weighted median differs from the unweighted
  (NumPy-style averaged) median for even sample counts. Signed weights follow
  reference arithmetic; all-zero weights raise.
- `get_params` / `set_params` use typed records and named partial updates.
  Classifier `strategy` changes take effect at the next fit; `random_state`
  and `constant` are read at inference.
- `set_fit_request` / `set_score_request` / `get_metadata_routing` are typed
  (`FitScoreMetadataRequestProvider`) and survive clone and persistence; see
  [interfaces](interfaces.md).
- `get_n_features_in()` raises before fit and when X had no feature axis
  (rank-one X clears `n_features_in_`).

## Known gaps and numerical limits

- No sparse X, sparse targets or sparse output; `sparse_output_` is always
  false after fit. No silent densification.
- Classifier `score` covers weighted accuracy and multilabel subset accuracy.
  Continuous and multiclass-multioutput targets raise. Cross-kind label
  comparison is undefined: integral floats against integer classes count as
  unequal, and strings count as unequal where sklearn raises.
- No `feature_names_in_`, HTML repr, pickle or Python object protocol.
- `__sklearn_tags__` is partial: dense ranks and target layout only.
- Median and quantile fits use insertion sort (quadratic worst case); intended
  for small problems.
- `score` returns NaN R² for fewer than two samples without a warning object.

## Persistence

`DummyRegressorSchema[dtype]` and `DummyClassifierSchema[multioutput, dtype]`
in `moxie.dummy_serialization`, used with `save_model` / `load_model` (see
[serialization](serialization.md)). Load with the same compile-time
parameters. Fitted and unfitted state round-trip, including request aliases
(schema 2; schema 1 files load with unset requests). Integer `random_state`
is stored; the global or caller-owned RNG stream is not.

## Notebooks

- [plot_likelihood_ratios.ipynb](../notebooks/dummy/plot_likelihood_ratios.ipynb)
- [plot_poisson_regression_non_normal_loss.ipynb](../notebooks/dummy/plot_poisson_regression_non_normal_loss.ipynb)
