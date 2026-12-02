# Multiclass meta-estimators (`moxie.multiclass`, mirrors `sklearn.multiclass`)

`OneVsRestClassifier`, `OneVsOneClassifier` and `OutputCodeClassifier` wrap a
binary classifier or regressor and fit one clone per label, class pair or code
bit. Features are dense NuMojo `NDArray[dtype]` (Float32 or Float64, chosen by
the wrapper's `dtype` parameter, default Float64), or a numeric
`ColumnTable[dtype]`. Outer targets are rank-one (or `(n, 1)`) Int64 or
integral Float32/Float64 arrays, or `StringTarget` with `kind=StringLabels`.
OvR also fits dense 0/1 multilabel indicator matrices. The shared label
utilities are documented separately under `moxie.utils.multiclass`.

## Public API

| Name | Status | Key notes |
| --- | --- | --- |
| `OneVsRestClassifier` | implemented | `fit`, `partial_fit` (incremental components), `predict`, `decision_function`/`predict_proba` when the component has them, `score`; multilabel indicators; `n_jobs`, `verbose`. |
| `OneVsOneClassifier` | implemented | `fit`, `partial_fit`, `predict`, `decision_function` (votes + confidence), `score`; precomputed kernels sliced per pair; no `predict_proba` (as in sklearn). |
| `OutputCodeClassifier` | implemented | `code_size`, `random_state`, `n_jobs`; `fit`, `predict`, `score` only (as in sklearn). |

Also exported: `OneVsRestParams`, `OneVsOneParams`, `OutputCodeParams`
(typed parameter records), `BinaryComponent` (OvR/OC fitted child: estimator
or constant), `BinaryAdapter`, `StringLabels`, `StringTarget`, and the
capability traits `MulticlassClassifier`, `MulticlassDecision`,
`MulticlassProbability`, `PairwiseInput` with the helper `pairwise_input`.
Model-file schemas are in `moxie.multiclass_serialization`:
`OneVsRestClassifierSchema`, `OneVsOneClassifierSchema`,
`OutputCodeClassifierSchema`, `BinaryAdapterSchema`.

Type signature (all three): `Wrapper[E, dtype=DType.float64, label=DType.int64,
kind=NumericLabels[label]]`. `E` must be `SupervisedEstimator & Predictor &
Copyable`, with `E.Input == NDArray[dtype]`, and conform to `RegressorMixin`
or to `ClassifierMixin` with `DecisionFunction` and/or `ProbabilityPredictor`.
OutputCode requires `DecisionFunction` or `ProbabilityPredictor` even for
regressors.

## Usage

```mojo
from moxie.linear_model import LogisticRegression
from moxie.multiclass import BinaryAdapter, OneVsRestClassifier, OutputCodeClassifier
from moxie.svm import LinearSVC
from moxie.utils._random import RandomState

var ovr = OneVsRestClassifier(LogisticRegression())
_ = ovr.fit(X, y)                     # y: NDArray[int64]
var proba = ovr.predict_proba(X)

var svc = OneVsRestClassifier(BinaryAdapter(LinearSVC(random_state=0)))
_ = svc.fit(X, y)

var rng = RandomState(42)
var ecoc = OutputCodeClassifier(LogisticRegression())
_ = ecoc.fit(X, y, random_state=rng)  # borrows a caller-owned stream
```

String labels:

```mojo
from moxie.multiclass import OneVsOneClassifier, StringLabels, StringTarget

var model = OneVsOneClassifier[MyBinaryClassifier, kind=StringLabels](MyBinaryClassifier())
var y = StringTarget(["north", "south", "north"])
_ = model.fit(X, y)
var predicted = model.predict(X)  # StringTarget, rank one
```

## Components

Components receive rank-one Int64 binary codes: 0/1 for OvR and OvO, and for
OutputCode −1/+1 when the component has `DecisionFunction`, otherwise 0/1.
Regressors may declare Float32/Float64 targets; codes are converted exactly.
Decisions must be `(n,)` or `(n, 1)`; probabilities a dense `(n, 2)` array or a
`List` holding one Float64 `(n, 2)` matrix.

- Direct: `LogisticRegression`, `RidgeClassifier`, `DecisionTreeClassifier`
  (Float32 features, `DecisionTreeClassifier[DType.int64]`),
  `KNeighborsClassifier[Y=NDArray[DType.int64]]`, `MultinomialNB`,
  `ComplementNB`, `BernoulliNB`, `CategoricalNB` with
  `NumericDomain[DType.int64]`, and `KernelRidge` (OvR and OvO only; OutputCode
  needs a decision or probability method).
- Through `BinaryAdapter`, which converts Int64 codes to the component's
  native target type (Bool, signed/unsigned integers, Float32/64, `String`,
  `StringTarget`, arrays) and predictions back: `SVC`, `NuSVC`, `LinearSVC`,
  `LinearDiscriminantAnalysis`, `QuadraticDiscriminantAnalysis`,
  `GaussianNB`, `DummyClassifier`, pipelines, and `LogisticRegression` with
  non-Int64 labels. Boolean and unsigned component labels accept only 0/1, so
  use a signed domain for margin-based OutputCode.
- A refitting `GridSearchCV`/`RandomizedSearchCV` can be the component when
  its adapter exposes the wrapper's dense feature and binary target types.

## Behavior

- `classes_` is sorted (`NDArray[label]` or `List[String]`); multilabel OvR
  uses column indices. `get_classes()` returns an owned snapshot.
  `n_classes_()`, `multilabel_()` and `label_binarizer_()` (OvR) are methods.
- OvR: argmax of component scores (first wins ties); two classes threshold at
  0 for decisions, 0.5 for probabilities and regressors. Multilabel
  probabilities are marginal, not row-normalized; the threshold is chosen from
  the first fitted component, as in sklearn. One-class targets and constant
  indicator columns use constant components.
- OvO: `decision_function = votes + s / (3 (|s| + 1))`; regressors vote only
  for predictions exactly 0 or 1. With a `PairwiseInput` component returning
  `True`, fit slices the square kernel per pair and stores
  `pairwise_indices_`; prediction slices columns with those indices.
  OvR propagates `PairwiseInput`; OutputCode does not, matching sklearn.
- OutputCode: `code_book_` is Float64 `(K, int(K * code_size))`; integer seeds
  reproduce NumPy legacy draws; decoding uses sklearn's expanded squared
  Euclidean distance, first minimum wins.
- `partial_fit`: requires `IncrementalClassifier` components with
  `Classes = NDArray[int64]`; the first call needs all classes. OvR can update
  multilabel models only after an ordinary indicator fit. OvO pairs that see
  no rows stay unfitted; pairwise updates slice rows only and clear
  `pairwise_indices_`.
- `n_jobs` follows joblib's rules (`None`/`1` serial, `-1` all logical cores,
  `0` raises) using shared-memory threads; results are identical to serial
  fits for deterministic components.
- Fit metadata: `fit(..., metadata=Dict[String, W])` routes sample weights to
  components exposing a fit request (`True` consumes `"sample_weight"`, an
  alias consumes its key); `groups_metadata=Dict[String, SplitLabels]` routes
  row groups. OvO subsets both per pair; OvR and OutputCode forward them whole
  to each nonconstant component. OvR and OvO also route weights in
  `partial_fit`. The wrappers implement `FitWeightRouter` so a parent pipeline
  can route through them.

## Differences from scikit-learn

- Component, feature dtype and label kind are compile-time parameters; a
  method (`decision_function`, `predict_proba`, `partial_fit`) exists only if
  the component type provides it. A constant first child cannot add a method
  dynamically. OvR's `has_predict_proba()` reports runtime availability for
  components such as SVC with `probability=True`.
- Numeric component targets that sklearn accepts directly may need
  `BinaryAdapter`.
- Fits and updates are transactional: a failed call keeps the previous model
  (sklearn can leave partial state). `fit`, `partial_fit` and `set_params`
  return a mutable borrow.
- `get_params` returns typed records with the component's own `Params`;
  nested parameters are typed fields, not `estimator__param` strings.
- Python warnings become `fit_warnings` lists (`UserWarning` for constant
  OvR columns, `DataConversionWarning` for column targets in OvO and
  OutputCode). Clones and loaded models start empty.
- `n_jobs` uses threads, not processes; negative values count logical cores
  and ignore affinity/cgroup limits; `joblib.parallel_config` has no
  equivalent. Components must be safe to fit concurrently on independent
  clones. OvR `verbose` prints native batch progress, not joblib's.
- OutputCode `random_state` is an integer or `None` (Moxie's shared stream);
  a mutable native stream can be borrowed per call via `fit(...,
  random_state=rng)`.
- Named tables: names are recorded on the wrapper; mixing tables and arrays
  uses positional columns without warnings; an array refit clears names.
- Multilabel `classes_` and predictions keep the `label` dtype; only 0/1
  indicator values are accepted (sklearn binarizes other two-valued matrices).

## Known gaps and numerical limits

- No sparse features or sparse indicator targets.
- Metadata routing covers typed sample weights and row groups only; no
  arbitrary fit parameters, no `set_score_request` (pass `sample_weight` to
  `score` directly) and no `set_partial_fit_request(classes=...)`.
- Outer labels are limited to Int64, integral Float32/Float64 and strings.
- OvR: fresh `partial_fit` with indicator targets is rejected; a
  multilabel-to-label-vector update with two labels reproduces sklearn's
  component truncation, after which `predict` raises.
- OvO string `partial_fit` sends integer 0/1 codes where sklearn sends empty
  strings and `"1"`; a single declared class raises (sklearn hits an
  `IndexError`). After a multiclass pairwise batch fit, width-checking
  components reject `partial_fit`.
- OutputCode: zero-width and overflowing codebooks raise `ValueError`; exact
  rational ties between codewords can resolve differently from sklearn's BLAS
  summation order (most common with tree components).

## Internal structure

`src/moxie/multiclass.mojo` re-exports from `_multiclass_ovr.mojo`,
`_multiclass_ovo.mojo`, `_multiclass_output_code.mojo`,
`_multiclass_contracts.mojo` (traits), `_multiclass_labels.mojo` (numeric and
string label kinds) and `_multiclass_binary.mojo` (binary-component helpers).
`BinaryAdapter` lives in `src/moxie/_classifier_binary_adapter.mojo`.
Persistence is in `src/moxie/multiclass_serialization.mojo`; pass the child's
schema as a type parameter (see [serialization](serialization.md)).

## Notebooks

- [plot_multiclass_overview](../notebooks/multiclass/plot_multiclass_overview.ipynb)
