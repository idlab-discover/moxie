# OneVsRestClassifier

`moxie.multiclass.OneVsRestClassifier` ports `sklearn.multiclass.OneVsRestClassifier`
for dense single-label targets and multilabel indicator matrices. It fits cloned
binary classifiers or regressors: one per label, or one for a single-label binary
problem. Multiclass prediction selects the highest score; multilabel prediction
thresholds each label independently. Parity is checked against the pinned scikit-learn revision in
[family.md](family.md).

```mojo
from moxie.multiclass import OneVsRestClassifier

var model = OneVsRestClassifier(MyBinaryClassifier(), n_jobs=None, verbose=0)
model.fit(X, y)                       # X: NDArray[float64] (n, p), y: NDArray[int64] (n,)
var labels = model.predict(X)         # NDArray[int64], values from classes_
var scores = model.decision_function(X)  # only if the component has decision_function
var proba = model.predict_proba(X)       # only if the component has predict_proba
```

See [examples/multiclass_one_vs_rest.mojo](../../examples/multiclass_one_vs_rest.mojo) for a runnable program.

## Type parameters and the component contract

`OneVsRestClassifier[E, dtype=DType.float64, label=DType.int64]`:

| Parameter | Meaning |
| --- | --- |
| `E` | `SupervisedEstimator & Predictor & Copyable`, conforming to `RegressorMixin`, or to `ClassifierMixin` with `DecisionFunction` and/or `ProbabilityPredictor` |
| `dtype` | Feature dtype; `E.Input` must be `NDArray[dtype]` |
| `label` | Class label dtype: `int64`, `float32` or `float64` |

Each classifier receives a rank-one `NDArray[DType.int64]` of 0/1
codes from one label column. Regressors may additionally declare
`NDArray[DType.float32]` or `NDArray[DType.float64]` targets. Moxie converts
the codes exactly to the declared dtype before fitting. Component decision
values must be `NDArray[float32/float64]` of shape `(n,)` or `(n, 1)`.
Probabilities may be a dense `(n, 2)` Float32 or Float64 array or a
`List[NDArray[float64]]` containing one such Float64 matrix.
Regressor predictions may be a Float32 or Float64 array or a
`Variant[NDArray[DType.float32], NDArray[DType.float64]]`
of shape `(n,)` (an `(n, 1)` column is also flattened). Incompatible dtypes
fail to compile; malformed score shapes raise `ValueError`.

## Behavior

| Item | Behavior (matches sklearn unless noted) |
| --- | --- |
| `classes_` | Sorted unique labels, or column indices `0..n_labels-1` for multilabel; `NDArray[label]` |
| `label_binarizer_()` | Owned snapshot of the fitted preprocessing `LabelBinarizer` for numeric and string targets |
| `estimators_` | `List[BinaryComponent[E]]`: one per label; single-label binary fits use one component |
| `n_classes_()` | `len(classes_)` (1 after a one-class fit) |
| `multilabel_()` | `True` after fitting an indicator matrix, otherwise `False` |
| `n_features_in_` | `Optional[Int]`, recorded from rank-two `X` |
| `feature_names_in_` | `Optional[List[String]]`, recorded in column order by named batch fits or the first incremental update |
| `predict` | Argmax of component scores, first class wins ties; NaN scores propagate like `np.maximum`. Two classes: strict threshold 0.5 for regressors; for classifiers, 0.0 on `decision_function`, else 0.5 on P(positive) |
| `decision_function` | `(n,)` for one component, else `(n, K)`; widened to Float64 |
| `predict_proba` | `(n, K)` positive-class probabilities, rows normalized when nonzero only for single-label targets; `(n, 2)` for one component |
| `score` | Mean accuracy, or exact-match subset accuracy for multilabel; optionally weighted |
| One-class fit | sklearn's `_ConstantPredictor`: `BinaryComponent.is_constant()`, predicts the single class, probability `[1, 0]` |

For regressor components, a prediction score comes from `predict(X)`, even
when the component also provides `decision_function`. For classifier components,
it comes from `decision_function` when available, otherwise from
`predict_proba(X)[:, 1]`. The wrapper remains a classifier: its `score` computes
accuracy. Public `decision_function` and
`predict_proba` retain their component-method semantics and compile-time
availability; neither method is synthesized from regressor predictions.

`label_binarizer_()` raises `NotFittedError` before the first successful
`fit` or `partial_fit`. The first incremental batch fits it on the full
declared class domain. Later batches keep that binarizer. A successful ordinary
fit replaces it, including when switching between single-label and multilabel
targets. Failed fits and updates preserve it.

Use the returned object's `transform` and `inverse_transform` to convert
between labels and dense Int64 indicator matrices. Binary and one-class targets
produce a single column. For a wrapper using `StringTarget`, pass
`target.values()` to the binarizer and collect its inverse as `List[String]`.
The snapshot follows the native preprocessing API and uses
`sparse_output=False`. Editing it leaves the classifier unchanged.

### Configured probability availability

When the component implements `ProbabilityAvailability`, OvR also
implements it. Call `has_predict_proba()` to check the prototype before fit
and the first fitted component after fit. A constant first component supplies
probabilities. Replacing the prototype changes availability on the next fit.
For example, wrap `BinaryAdapter(SVC[Int8](probability=True))` to enable
probabilities on nonconstant SVC components.

Mojo resolves the method at compile time. For configurations where sklearn
hides it, the call raises an `AttributeError`-prefixed Mojo error.

### Dense multilabel targets

Pass an `NDArray[label]` of shape `(n_samples, n_labels)` containing 0/1,
with at least two label columns. Each column is fitted independently; a sample
can receive zero, one or several labels. `predict` returns a dense 0/1 array
of the same label dtype and column count. `decision_function` and
`predict_proba` return `(n_samples, n_labels)` arrays. Probabilities are marginal
per-label probabilities and are **not row-normalized**. `score` counts a sample
as correct only when every label matches; weights apply to whole samples.

```mojo
# Y: NDArray[int64], e.g. rows [1, 0, 1], [0, 1, 1], ...
model.fit(X, Y)
var indicators = model.predict(X)  # (n_samples, n_labels)
var subset_accuracy = model.score(X, Y)
```

Always-absent and always-present columns use constant components with decision
values and probabilities 0 and 1 respectively. As in sklearn, the prediction
threshold is selected from the **first fitted component** for all columns; a
constant first component selects 0.5, including when later components use
margins. Otherwise the usual classifier/regressor threshold applies.

`fit_warnings` records a `UserWarning` for a single-class target or each
constant indicator column. The records use column order, including with
parallel fitting. A successful `fit` or `partial_fit` replaces the previous
records, and a failed call preserves them. Cloning and loading a model start
with an empty list. Floating-point labels use the native label binarizer's
number formatting.

An `(n, 1)` target retains sklearn's single-label behavior. Empty targets and
non-0/1 indicator values are rejected. Unlike sklearn's permissive target
inference, nonstandard two-valued matrices (e.g. 0/2) are not binarized.
`classes_` and predictions retain the compile-time `label` dtype, whereas
sklearn uses integer column indices and integer indicator predictions even
for floating-point indicator inputs. Sparse targets remain unsupported.

Fit validates the target like `LabelBinarizer` (via
`moxie.utils.multiclass`): continuous, NaN, multioutput and out-of-int64-range float
labels raise `ValueError`. An `(n, 1)` column target is accepted and flattened.
State is committed only after every component fits; a failed fit leaves the
previous model intact (sklearn may leave partial state).

## Named inputs

Pass a numeric `ColumnTable[dtype]` from `moxie.compose` to `fit` or `partial_fit`,
including calls using `metadata`. The wrapper owns the column names and
passes the numeric matrix to each component using its existing array
contract. `predict`, `score`, and the optional `decision_function` and
`predict_proba` accept tables of the same dtype. When training has recorded
names, table inference requires identical names in the same order.

A successful named batch fit replaces `feature_names_in_`. The field is
`None` on an unfitted estimator or clone and after a successful
array batch refit. The pinned sklearn wrapper can retain old names after
an array refit. Array calls use positional columns, and switching between
named and unnamed input for inference does not emit sklearn's name warning.
The first successful `partial_fit` on a fresh wrapper records names if it
receives a table. Later updates preserve that choice and validate the names
and order when both the training state and the new input have names. Failed
fits and updates preserve the previous names. The pinned sklearn incremental
path records names on the children. Moxie records them on the wrapper and
passes numeric input to the children. Native model files preserve the wrapper's
names for continued training.

The production check builds `tests/multiclass/test_discrete_nb_component.mojo`
and passes its executable to `tests/multiclass/ovr_metadata_parity.py` with
`--feature-names` and `--incremental-feature-names`. The pinned sklearn
environment needs pandas for these checks.

## Batch fit metadata

Use the `metadata` keyword to route sample weights to a component that
implements weighted fit and exposes a fit request. Supply a
`Dict[String, E.SampleWeight]` with the component's native weight type.
Passing the dictionary enables routing for that fit, in place of scikit-learn's
configuration context and dynamic keyword arguments.

```mojo
from moxie.multiclass import OneVsRestClassifier
from moxie.naive_bayes import MultinomialNB, NumericDomain

var component = MultinomialNB[NumericDomain[DType.int64]]()
_ = component.set_fit_request(sample_weight=String("training"))
var model = OneVsRestClassifier(component^)
var metadata = Dict[String, List[Float64]]()
metadata["training"] = weights.copy()  # one weight per row of X
_ = model.fit(X, y, metadata=metadata)
```

A `True` request consumes `"sample_weight"`. An alias consumes only the
aliased key. Passing `"sample_weight"` to an unset request raises
`UnsetMetadataPassedError`. Unknown keys, including declined weights,
raise `TypeError`. An empty dictionary selects the unweighted fit.
The same requested weights go to every nonconstant component, including
multilabel fits. Constant components skip child fit as in scikit-learn.
Clone preserves the prototype's request through its component clone.
The wrapper's `score` continues to accept explicit sample weights.

For a component implementing `FitWeightRouter`, such as a pipeline, use the
component's `FitMetadataWeight` type. One dictionary can supply distinct
aliases to different steps. For example, a `StandardScaler` followed by
`BinaryAdapter(GaussianNB())` accepts a dictionary of Float64 arrays. Set
the scaler's fit request to `"scale"` and GaussianNB's to `"train"`. The
pipeline converts the `"train"` array to GaussianNB's native weight list.

OvR also implements `FitWeightRouter` when its component supports this form
of routing or the weighted leaf contract above. A parent pipeline can inspect
the owned request snapshots with `get_fit_weight_requests()` and route the
same dictionary through OvR. Use compatible dictionary value types across
the pipeline, and pass the dictionary using the parent's `metadata` keyword.
OvR consumes the component's requests and leaves sibling keys to the parent.
The native contract and pinned scikit-learn comparison are reproducible with
the locked toolchain and assembled dependencies. The comparison checks weighted
class counts exactly and allows absolute error up to `2e-12` for Float64
scaling statistics and probabilities to account for rounding.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/multiclass/test_ovr_nested_fit.mojo -o builds/ovr_nested_fit
builds/ovr_nested_fit
builds/reference-env/bin/python tests/multiclass/ovr_metadata_parity.py builds/ovr_nested_fit --nested-fit
```

### Row groups

When the component implements `FitGroupsRequestProvider`, pass a typed
`groups_metadata` dictionary to `fit`. OvR resolves the component's group
request and forwards the full set of row groups to every nonconstant binary
fit. Components using `FitGroupsWeightRouter` can receive groups and sample
weights together. For example, a `CalibratedNumericClassifierCV` over
`GaussianNB[NumericDomain[DType.int64]]` with `GroupKFold(3)` requests
`SplitLabels` under the key `"groups"`.

```mojo
var groups_metadata = {"groups": SplitLabels(group_ids)}
_ = model.fit(X, y, groups_metadata=groups_metadata)
_ = model.fit(X, y, groups_metadata=groups_metadata, metadata=weights)
```

These overloads accept dense arrays and named numeric `ColumnTable` inputs.
A parent `Pipeline` can also accept these dictionaries and route them to OvR.
Use the component's native value type in each dictionary, with group labels
aligned to the rows of X. These keywords supply scikit-learn's fit metadata
through Mojo's typed API.

The grouped calibration comparison checks exact class order and predictions
and allows absolute error up to `1e-7` for differences in sigmoid calibration
optimizer convergence.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/multiclass/test_ovr_grouped_fit.mojo -o builds/ovr_grouped_fit
builds/reference-env/bin/python tests/multiclass/ovr_grouped_fit_parity.py builds/ovr_grouped_fit
```

## Single-label incremental fitting

`partial_fit(X, y, classes=None)` is available when `E` implements
`IncrementalClassifier` with `Classes = NDArray[DType.int64]`. The wrapper also
conforms to `IncrementalClassifier`; its `Classes` type is `NDArray[label]`.

```mojo
var model = OneVsRestClassifier(MyOnlineBinaryClassifier())
model.partial_fit(X_first, y_first, classes=all_classes.copy())
model.partial_fit(X_next, y_next)
```

On the first call, supply a nonempty rank-one array containing every possible
class. Classes are sorted and deduplicated. A batch may omit any class; later
`classes` arguments may reorder or repeat labels but must describe the same
set. Unknown batch labels are rejected. Targets may be rank one or `(n, 1)`.

Each component receives binary targets and `classes=[0, 1]` on **every** update.
There is one component for one or two declared classes, otherwise one per class.
Unlike ordinary `fit`, incremental batches never substitute constant predictors:
even an all-zero or all-one column updates a real component. A one-class problem
sends all-zero targets. Components retain learned state across calls; replacing
the prototype through `set_params` affects future clones, not existing components.
Normal `fit` replaces incremental state, and `clone` returns an unfitted wrapper.
Updates after a single-label `fit` are supported unless that fit created a
constant component, which has no incremental method.

Multilabel updates require an ordinary indicator `fit` first, with both 0 and
1 present in every column so that every component supports incremental updates.
Subsequent indicator batches must retain all columns in their original order;
a label absent from a batch is an all-zero column, not a removed column.
All-zero and all-one batches update the existing components normally. Optional
class declarations describe the same column indices `0..n_labels-1` and may
repeat or reorder them. A constant component created by `fit` rejects any
update that selects it.

Fresh indicator `partial_fit` calls are rejected, even with classes supplied:
the pinned sklearn implementation fits its label binarizer on declared classes,
which establishes single-label mode. Updates cannot change a single-label model
to multilabel mode. Dense target binarization reuses Moxie's preprocessing
`label_binarize`; it does not require a local preprocessing implementation.

After a multilabel `fit`, label-vector batches are also accepted when their
values belong to `classes_`. They are binarized against that class set while
`multilabel_` stays true. For exactly two labels, the reference produces one
binary column and drops the second component; `predict` then raises because
the component count no longer matches the class count. Decision values remain
rank one, and probabilities have two columns. Later indicator batches update
only the retained component. A new ordinary `fit` restores the full component
set. Prefer consistently shaped indicator batches when training a multilabel problem.

Incremental regressors remain unsupported.

Updates run on copies of learned components and install results only after all
updates succeed. As with ordinary fit, this differs from sklearn's possible
partial state after an error. Components must provide independent fitted copies
for this guarantee; copies with explicitly shared mutable storage cannot be
rolled back. Component validation governs feature-count consistency.

## Incremental fit metadata

Use `partial_fit(X, y, classes=all_classes.copy(), metadata=metadata)` with
a component that implements `WeightedIncrementalClassifier` and
`PartialFitMetadataRequestProvider`. The dictionary has type
`Dict[String, E.PartialFitWeight]`. For the MultinomialNB component above,
call `component.set_partial_fit_request(sample_weight=String("training"))`
before constructing the wrapper and pass the batch's `List[Float64]` under
`"training"`. An empty dictionary uses the unweighted update. The same key
validation applies as for batch fit, and each method uses its own request.
When starting from an unfitted wrapper, supply `classes` on the first update.
Each component receives the current batch's weights and the binary classes `[0, 1]`.

## Parallel fitting

`n_jobs` follows joblib's `Parallel` rules and affects `fit` and `partial_fit`:

| `n_jobs` | Workers |
| --- | --- |
| `None`, `1` | Components fit one after another on the calling thread |
| `k > 1` | Up to `k` MAX CPU worker threads, never more than there are components |
| `-1` | One per logical core; `-k` means all but `k - 1`, and at least one |
| `0` | `ValueError: n_jobs == 0 in Parallel has no meaning`, raised after the target is validated and before `X` is checked or any component fits |

Each task fits its own clone (or updates a fitted copy) into a fixed slot, so
`estimators_` keeps its usual order and the fitted model is identical for
every `n_jobs` (for deterministic components). If several components fail, the
error of the first one in fit order is raised, as in a sequential fit, and the
previous model is kept. Prediction is sequential, as in sklearn.

## Parameters

`get_params(deep)` returns `OneVsRestParams[E.Params]` holding the component's
own parameter record plus `n_jobs` and `verbose`; `set_params` accepts the same
record. Keyword overloads `set_params(n_jobs=..., verbose=...)` and
`set_params(estimator=...)` cover partial updates. `clone` returns an unfitted
wrapper around a clone of the component. As in sklearn, a negative `verbose`
is accepted on assignment and rejected with `ValueError` when `fit` or
`partial_fit` starts.

Positive `verbose` reports batch fitting progress. A parallel fit first prints
the number of native worker threads. Completed batches print the number of
component tasks, including constant columns, and elapsed seconds. Levels 1
through 49 write to stderr, and levels 50 and above write to stdout. Level 0
and every `partial_fit` are quiet.

## Native model files

Use `OneVsRestClassifierSchema` with Moxie's [experimental model format](../serialization.md).
Choose the component schema and the wrapper's feature and label types at
compile time.

```mojo
from moxie.multiclass_serialization import OneVsRestClassifierSchema
from moxie.naive_bayes import NumericDomain
from moxie.naive_bayes_serialization import MultinomialNBSchema
from moxie.serialization import load_model, save_model

comptime Child = MultinomialNBSchema[NumericDomain[DType.int64]]
comptime Schema = OneVsRestClassifierSchema[Child.Model, Child]
var model = Schema.Model(Child.Model(alpha=0.5), n_jobs=2)
_ = model.fit(X, y)
save_model[Schema](model, "ovr.moxie")
var restored = load_model[Schema]("ovr.moxie")
var predictions = restored.predict(X)
```

Fitted and unfitted round trips preserve the current estimator template,
`n_jobs` and `verbose`. A fitted model also retains its binary components,
constant outputs, class order and optional feature names. The loader restores
the dense `label_binarizer_()` from ordered classes and target kind. It
restores each component through its schema without refitting. Incremental
components can resume `partial_fit` with their fitted counts and template
metadata requests when their schema preserves them.

Set `dtype` to match the component's feature dtype. Pass `label` for a numeric
target dtype or `kind=StringLabels` for string targets. For numeric List
components, pass the matching
[`BinaryAdapterSchema`](one_vs_one.md#native-model-files) as the component schema.

The focused contract and parity check use MultinomialNB in both feature dtypes.
They compare class order, binary class counts, predictions and binarizer
round trips exactly. The probability comparison allows absolute error `1e-14`
and relative error `1e-12` for floating-point rounding.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/multiclass tests/multiclass/test_discrete_nb_component.mojo -o builds/ovr_serialization
builds/reference-env/bin/python tests/multiclass/ovr_metadata_parity.py builds/ovr_serialization --serialized
```

## Differences from scikit-learn

- `n_jobs` runs components on threads that share memory, not in loky worker
  processes. `E.fit` and `E.partial_fit` must therefore be safe to run concurrently
  on independent clones or fitted copies that read the same `X`; a component
  that mutates process-global state should be fitted with `n_jobs=None`. Negative values count
  `std.sys.num_logical_cores()`, which ignores the CPU-affinity and cgroup
  limits joblib honours, and `joblib.parallel_config` has no equivalent.
- Verbose output uses native thread and batch completion messages. The message
  format and frequency differ from joblib's per-task progress output.
- The component type must supply a decision or probability trait for OvR to
  expose the corresponding method. Sklearn may also expose a method solely
  because the first fitted component is constant.
- Sparse inputs remain deferred. Unsupported targets raise or fail to compile.

## Validation

`pixi run test` runs `tests/multiclass/test_ovr.mojo` (shapes, ordering, binary and
one-class cases, ties, invalid inputs, unfitted errors, refits, failed fits,
clone/params, weighted score, multilabel subset accuracy and transitions
between single-label and multilabel fits) and compile-time capability rejections.
After local dependency assembly, check the production MultinomialNB composition
with the locked Mojo compiler and the pinned scikit-learn environment:

```bash
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/multiclass/test_discrete_nb_component.mojo -o builds/ovr_nb
builds/reference-env/bin/python tests/multiclass/ovr_metadata_parity.py builds/ovr_nb
```

The parity runner checks batch fits and incremental checkpoints for single-label
and dense multilabel targets. It compares the binarizer's target type, encoded
shape, class order, indicator values and inverse-transformed labels exactly.
Numeric checkpoints also compare predictions and fitted component class counts
exactly. The probability tolerance is `rtol=1e-12`, `atol=1e-14` for Float64
accumulation and normalization in both feature dtypes.
The same runner checks verbose stream selection, completion counts, and the
fitted results for quiet, serial, parallel, weighted multilabel, binary,
one-class, incremental, and failed fits.

For constant-target warnings with `BinaryAdapter(GaussianNB())`, build
`tests/multiclass/test_ovr_target_warnings.mojo` and pass its executable to
`ovr_metadata_parity.py` with `--target-warnings`. This compares warning
categories, messages, class order, and predictions exactly and probabilities
with the tolerance above.

`tests/multiclass/test_parallel.mojo` checks joblib's `n_jobs` resolution, that parallel
fits are bitwise identical to sequential ones across repeated runs, where the
`n_jobs=0` error falls in the validation order, and that the first failing
component's error is reported.
`pixi run parity` runs `tests/multiclass/ovr_parity.py`: scikit-learn's own
`OneVsRestClassifier` wraps Python twins of the test components in
`tests/multiclass/ovr_fixtures.mojo`, and 181 cases (1, 2, 3 and 5 classes; decision-only,
probability-only and dual classifiers; Float32/Float64 regressors, including
regressors with a distinct decision method; integer and float labels; exact ties;
NaN inputs and binary threshold boundaries; 2, 3 and 5 multilabel columns,
constant columns, Float32/Float64 indicators and multilabel threshold boundaries) must match. Classes, component
counts, predictions and unweighted scores must match exactly. Decision values must agree within 1e-12 relative,
which covers FMA contraction. Probabilities must agree within 5e-11 relative,
because the fixture's Mojo `std.math.exp` differs from libm by up to ~1e-11.
These components are test doubles: parity covers the one-vs-rest logic, not any
particular base classifier.

`tests/multiclass/test_ovr_partial_fit.mojo` covers class declarations, missing batch classes,
state retention, clone/reset behavior, invalid updates, and multilabel transitions.
`tests/multiclass/ovr_partial_fit_parity.py` compares 324 batch checkpoints against sklearn:
one, two, three and five classes; all supported label dtypes; sequential and
parallel updates; column targets; and updates following ordinary fit. It compares
component update/sample/positive counts as well as classes, output shapes,
predictions, decisions and probabilities. Quarter-grid arithmetic is exact;
probabilities allow 1e-14 relative / 1e-15 absolute rounding error. The components
are paired test doubles, not production incremental classifier implementations.

Incremental parity also checks multilabel fit-to-update transitions, all-zero
and all-one batches, vector transitions, two-label component truncation, and
reference rejections for fresh indicators, changed widths/classes and constant
components. The two-label vector transition also checks the reference prediction
error after component truncation.

## String labels

Select `kind=StringLabels` and pass shared `StringTarget` values. For example:

```mojo
from moxie.multiclass import OneVsRestClassifier, StringLabels, StringTarget

var model = OneVsRestClassifier[MyBinaryClassifier, kind=StringLabels](MyBinaryClassifier())
var y = StringTarget(["north", "south", "north"])
model.fit(X, y)
var predicted = model.predict(X)  # StringTarget, rank one
```

`classes_` is an owned `List[String]` in sorted Unicode order. Predictions are
rank-one `StringTarget` values; an `(n, 1)` training column can be supplied as
`StringTarget(values, n, 1)`. Empty strings and non-ASCII labels are supported.
Multi-column string targets are rejected. Component targets remain numeric
binary codes. Decision/probability columns follow `classes_` order where those
methods are available. Cloning, refitting, parallel fitting and weighted accuracy
have the same semantics as with numeric labels.

The existing `label=DType...` parameter continues to select numeric label dtype
by default. `kind` selects the target representation; the implementation's
`ClassValues` and `Domain` parameters must retain their defaults.

With incremental components, `partial_fit` also accepts string targets. Pass
`classes=StringTarget([...])` on the first call. Later declarations must contain
the same sorted unique classes, and batch labels must belong to that domain.

## Dense precomputed inputs

OvR forwards the full input matrix to each binary component during fitting
and inference; it needs no per-pair indices. It implements `PairwiseInput`
and delegates `pairwise_input()` to the template estimator, matching sklearn's
pairwise tag. Components without that capability default to non-pairwise.
See [the OvO capability contract](one_vs_one.md#dense-precomputed-kernels).
Square-kernel and prediction-width validation are the component's responsibility.
The pairwise parity suite checks full-matrix forwarding and tag propagation
against pinned sklearn using recording components.
