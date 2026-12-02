# Semi-supervised learning (`moxie.semi_supervised`, mirrors `sklearn.semi_supervised`)

`LabelPropagation`, `LabelSpreading` and `SelfTrainingClassifier` are
implemented for dense CPU NuMojo `NDArray` features of `DType.float32` or
`DType.float64` (default Float64), or a typed `ColumnTable` for named features.
Graph estimators support the RBF kernel and typed dense callable affinities;
`kernel="knn"` and sparse input are not implemented. Self-training wraps a
native classifier through an explicit, statically typed adapter.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `LabelPropagation` | partial | Hard clamping. `kernel="rbf"` (default) or `"callable"` with a typed `affinity` provider; `"knn"` raises at fit. Defaults `gamma=20`, `n_neighbors=7`, `max_iter=1000`, `tol=1e-3`, `n_jobs=None`. |
| `LabelSpreading` | partial | Soft clamping with normalized graph, `alpha=0.2`, `max_iter=30`; same kernel limits as above. |
| `SelfTrainingClassifier` | implemented | `threshold=0.75`, `criterion="threshold"` or `"k_best"`, `k_best=10`, `max_iter=10` (`None` = unlimited), `verbose=False`. Requires an explicit estimator adapter. |

Mojo-only exports:

| Name | Purpose |
| --- | --- |
| `SemiSupervisedClassifier` | Trait implemented by the graph estimators (classifier + probabilities). |
| `GraphClassifierAdapter` | Wraps a `LabelPropagation` / `LabelSpreading` as a self-training base. |
| `GaussianNBAdapter` | Wraps native `GaussianNB` (prediction, probabilities, log probabilities, weighted score). |
| `LogisticRegressionAdapter` | Wraps native `LogisticRegression` with Int labels; adds decision values. |
| `CalibratedClassifierAdapter` | Wraps `CalibratedClassifierCV` (Float64 features, integral labels within ±(2^53 − 1)). |
| `SVCAdapter`, `CallableSVCAdapter`, `adapt_floating_svc` | Wrap native `SVC` with built-in kernels, a typed `KernelProvider`, or Float32/Float64 class labels. Precomputed kernels are rejected. |
| `ClassifierAdapter`, `NumericClassifierAdapter` | Generic adapter for any native classifier with a class getter or explicit class/probability reader (LDA, BernoulliNB, KNN, trees, nested self-training, ...). |
| `adapt_integral_classifier`, `adapt_floating_classifier`, `adapt_boolean_classifier` | Generic adapters that keep the source label type and use tagged (`Optional`) targets. |

## Usage

```mojo
from numojo import zeros, Shape
from moxie.semi_supervised import LabelPropagation

var X = zeros[DType.float64](Shape(3, 1))
X.unsafe_set(1, 1)
X.unsafe_set(2, 0.9)
var labels = List[Int]([0, 1, -1])           # -1 marks unlabeled rows
var model = LabelPropagation(gamma=2)
_ = model.fit(X, labels)
var predictions = model.predict(X)
var probabilities = model.predict_proba(X)   # Float64, columns in classes_ order
```

```mojo
from moxie.naive_bayes import GaussianNB
from moxie.semi_supervised import SelfTrainingClassifier, GaussianNBAdapter

var base = GaussianNBAdapter(GaussianNB())
var model = SelfTrainingClassifier(base^, threshold=0.75)
_ = model.fit(X, labels)
var probabilities = model.predict_proba(X)
```

## Differences from scikit-learn

- Labels: with `List[Int]` targets, `-1` is the unlabeled sentinel. Other label
  types (String, Float32, UInt64, Bool, ...) use `List[Optional[Label]]` with
  `None` for unlabeled rows, e.g.
  `LabelPropagation[DType.float64, RBFAffinity[DType.float64], String]()`.
  `SelfTrainingClassifier[type_of(base), integer_sentinel=False]` lets `-1` be a
  real class. Use explicitly typed target lists to select the right overload.
- Callable kernels are native providers implementing `DenseAffinity`
  (graph) or `KernelProvider` (SVC), passed as
  `kernel="callable", affinity=provider`. The provider returns a Float64
  training-by-query matrix. Python callables are not supported.
- `LabelPropagation` and `LabelSpreading` are specializations of one native
  `GraphClassifier`; the shared `GraphParams` record carries `alpha` for both,
  though propagation ignores it. `n_jobs` has no effect (RBF path is serial, as
  in the reference).
- `fit` and `set_params` mutate in place and return a mutable borrow.
  `get_params()` returns a typed record; nested `estimator__param` string
  routing is not supported. `moxie.base.clone` copies configuration only,
  recursively for the adapter. See [interfaces](interfaces.md).
- Warnings are not emitted as Python warnings: `converged_` and the
  `fit_warnings` list of `FitWarning` records (`category`, `message`) capture
  `ConvergenceWarning` (graph) and the fully-labeled / oversized-`k_best`
  `UserWarning`s (self-training) of the latest successful fit.
- Learned arrays are owned copies; `transduction_` is a label list (for
  self-training `List[Optional[Label]]`, `None` for still-unlabeled rows).
  `get_classes()` returns the fitted class order.
- `feature_names_in_` comes from `ColumnTable(X, names)` input (from
  `moxie.compose`); switching between named and positional input does not warn.
- Metadata routing is typed: `set_score_request(sample_weight=True | "alias")`
  on graph estimators (or on the base before wrapping), then
  `score(..., metadata={"alias": weights})` through a pipeline. Self-training
  routes score weights only; fit metadata is not routed.
- Self-training capabilities (`predict`, `predict_log_proba`,
  `decision_function`, weighted `score`) follow the adapter's traits at compile
  time and availability is checked on the fitted adapter at run time (e.g. SVC
  needs `probability=True` once pseudo-labeling runs). `has_predict_proba()` and
  `has_predict_log_proba()` report availability.
- k-best ties at the cutoff select the earliest input rows; sklearn's unstable
  partition can choose other rows and change later iterations.
- Float32 probabilities compare against the threshold cast to Float32.
- Composition: graph estimators and predicting self-training models can end a
  `moxie.pipeline` pipeline and be used with `moxie.model_selection` through a
  typed `CVAdapter`. Model-selection adapters accept `List[Int]` targets, not
  tagged targets.

## Known gaps and numerical limits

- `kernel="knn"` raises at fit; `n_neighbors` is validated but unused.
- Sparse features, targets, callable affinities and graph outputs are not
  supported and are never densified implicitly.
- No persistence schemas for this family.
- No native probability-capable `SGDClassifier` adapter, so sklearn's
  Newsgroups self-training gallery (SGD on sparse TF-IDF) cannot be reproduced
  literally; a dense `CountVectorizer` → `TfidfTransformer` → logistic
  self-training pipeline works.
- Disconnected samples give zero distribution rows at fit and IEEE NaN
  probabilities at prediction, as in the reference.
- Graph probabilities differ from sklearn by rounding (about 2e-9 absolute in
  Float64, 3e-5 in Float32); exact ties in `predict` choose the first class, so
  labels can flip on near-ties.
- `verbose=True` output format is not verified against sklearn.
- Python reflection, sklearn tags and exception classes are not provided;
  errors are Mojo `Error`s with descriptive prefixes.

## Internal structure

Code lives in `families/semi_supervised/src/moxie/semi_supervised/`:
`_label_propagation.mojo` (shared `GraphClassifier`), `_affinity.mojo` and
`_probability.mojo` (RBF affinity, normalization), `_self_training.mojo` and
`_contracts.mojo` (wrapper and adapter traits), and one `_*_adapter.mojo` file
per adapter family.

## Notebooks

- [plot_label_propagation_digits.ipynb](../notebooks/semi_supervised/plot_label_propagation_digits.ipynb)
- [plot_self_training_varying_threshold.ipynb](../notebooks/semi_supervised/plot_self_training_varying_threshold.ipynb)
- [plot_semi_supervised_versus_svm_iris.ipynb](../notebooks/semi_supervised/plot_semi_supervised_versus_svm_iris.ipynb)
