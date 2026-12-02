# OutputCodeClassifier

`moxie.multiclass.OutputCodeClassifier` implements scikit-learn's random
output-code strategy for dense features and numeric or string single-label targets.
It learns one binary classifier for each bit of a random codebook and predicts
the class whose codeword is closest to the component scores in Euclidean distance.

```mojo
from moxie.multiclass import OutputCodeClassifier

var model = OutputCodeClassifier(MyBinaryClassifier(), code_size=1.5, random_state=42)
model.fit(X, y)
var predicted = model.predict(X)
var accuracy = model.score(X, y)
```

[examples/multiclass_output_code.mojo](../../examples/multiclass_output_code.mojo) is runnable with the
included test component. That component demonstrates the interface; it is not
a port of a production binary classifier.

## Component and array types

`OutputCodeClassifier[E, dtype=DType.float64, label=DType.int64]` takes a
copyable binary classifier or regressor `E` with `NDArray[dtype]` features and
`NDArray[int64]` targets. It must implement `ClassifierMixin` or `RegressorMixin`, and either
`DecisionFunction` or `ProbabilityPredictor`.

When `E` has `DecisionFunction`, training targets are **−1 and +1**. Otherwise
they are **0 and 1**. A component that accepts only 0/1 targets cannot serve as
a margin component here. Decisions must be Float32/Float64 arrays of shape
`(n,)` or `(n, 1)`. Probabilities may be a dense `(n, 2)` Float32 or Float64
array or a `List[NDArray[float64]]` containing one such Float64 matrix.
The columns follow class order.
The wrapper prefers decisions for classifiers when both capabilities exist.
Regressors require rank-one `(n_samples,)` Float32/Float64 `predict` output;
column-shaped outputs are rejected. Decoding uses `predict` even when
`decision_function` exists. The decision capability still selects −1/+1 code
bits. A fit/predict-only regressor is rejected, matching sklearn parameter
validation.

`X` must be a nonempty dense matrix. `y` may be a vector or an `(n, 1)` column;
its dtype is `int64`, `float32` or `float64`, with finite integral-valued labels within the int64 range.
`classes_` and predictions preserve the label dtype. NaN/infinite features are
passed to the component, but nonfinite component scores are rejected by decoding.

The wrapper exposes `fit`, `predict`, `score`, `get_params`, `set_params` and
cloning. It does not expose `decision_function`, `predict_proba` or `partial_fit`,
matching scikit-learn's output-code wrapper.

## Configuration and learned state

| Name | Meaning |
| --- | --- |
| `estimator` | Unmodified component prototype; each nonconstant column fits a fresh clone |
| `code_size=1.5` | Number of components is `int(n_classes * code_size)` |
| `random_state=None` | Integer seed or Moxie's process-wide default stream |
| `n_jobs=None` | Component fitting workers; same native thread rules as [OvR](one_vs_rest.md#parallel-fitting) |
| `classes_` | Sorted unique labels |
| `code_book_` | Float64 array `(n_classes, n_estimators)`, containing −1/+1 or 0/1 |
| `estimators_` | Ordered `List[BinaryComponent[E]]`; constant columns use a constant predictor |
| `n_features_in_` | `Optional[Int]`, populated from the dense matrix on a successful fit |
| `feature_names_in_` | `Optional[List[String]]`, in training column order after a named fit |
| `fit_warnings` | `List[FitWarning]` from the most recent successful fit |

Fitting with a single-column numeric or string target records a
`DataConversionWarning` when the wrapper flattens the column. A successful fit
with a rank-one target clears the list, and a failed fit preserves it. Clones
and models loaded from native files start with an empty list.

One-class fits are supported. Duplicate codewords are retained; exact distance
ties choose the first class. Constant columns predict their actual code bit,
including −1. Repeated fits replace all learned state. If a fit fails, the
previous fitted model stays usable; sklearn may leave partial state instead.

Integer seeds reproduce NumPy legacy `RandomState` codebooks exactly: uniforms
are drawn in row-major order and thresholded strictly above 0.5. Each fit starts
a fresh stream for an integer seed. `None` advances Moxie's shared stream;
`moxie.utils._random.seed_global_random_state(seed)` can reset it. The stream is
released before component fitting, allowing components to use it themselves.
Moxie's default entropy source and singleton are independent of NumPy's.

Use `fit(X, y, random_state=rng)` to borrow a mutable native
`moxie.utils._random.RandomState` for one call. Reusing the same stream continues
from its current position. Pass it again for each fit that should use it.
The constructor and parameter record store only the seed/default setting.
The stream advances when the codebook is drawn, even if component fitting
later fails and the previous fitted model is preserved.

```mojo
from moxie.utils._random import RandomState
from moxie.linear_model import LogisticRegression
from moxie.multiclass import OutputCodeClassifier

var rng = RandomState(42)
var model = OutputCodeClassifier(LogisticRegression())
_ = model.fit(X, y, random_state=rng)
_ = model.fit(X, y, random_state=rng)
```

`get_params(deep)` returns `OutputCodeParams[E.Params]`. `set_params` accepts
that record, or partial keyword updates to `code_size`, `random_state`, `n_jobs`
or `estimator`. To explicitly clear an optional seed or worker count, pass
`Optional[Optional[Int]](Optional[Int](None))`. `clone` recursively clones
constructor configuration and returns an unfitted model.

## Batch fit metadata

Use `fit(X, y, metadata=...)` with components that expose a fit-weight route.
For a component implementing `WeightedSupervisedEstimator` and
`FitScoreMetadataRequestProvider`, use a `Dict[String, E.SampleWeight]`.
For example, `MultinomialNB` accepts `List[Float64]` weights.

```mojo
from moxie.multiclass import OutputCodeClassifier
from moxie.naive_bayes import MultinomialNB, NumericDomain

var component = MultinomialNB[NumericDomain[DType.int64]]()
_ = component.set_fit_request(sample_weight=String("training"))
var model = OutputCodeClassifier(component^, random_state=42)
var metadata = Dict[String, List[Float64]]()
metadata["training"] = weights.copy()
_ = model.fit(X, y, metadata=metadata)
```

A component implementing `FitWeightRouter`, such as a pipeline, can request
multiple weight aliases with a common `FitMetadataWeight` type. For example,
`StandardScaler` and `BinaryAdapter(GaussianNB())` can each receive a distinct
Float64 array. OutputCode also implements `FitWeightRouter` for these
components, so a parent pipeline can route weights to its own steps and to
the steps inside each nonconstant code column.

A `True` fit request consumes `"sample_weight"`. An alias consumes its own
key. Passing `"sample_weight"` to an unset fit request raises
`UnsetMetadataPassedError`. An explicit `False` request, an unrequested key,
or extra keys cause a `TypeError` for supplied metadata. An empty dictionary
uses the ordinary fit path.

Each nonconstant code column receives the full weight vector in the original
training-row order. The component validates its weights. Constant columns
skip component fitting. The same overload accepts `random_state=rng` for a
caller-owned stream. Invalid routing leaves the stream at its current position.
If a component subsequently rejects the weights, the previous fitted model
remains usable and the stream has advanced by the codebook draws.

### Row groups

A component with `FitGroupsRequestProvider` can request its typed row-group
values through `fit(X, y, groups_metadata=...)`. For example, a calibrator with
`GroupKFold` requests `"groups"` as a `SplitLabels` value.

```mojo
from moxie.calibration import CalibratedNumericClassifierCV
from moxie.model_selection import GroupKFold, SplitLabels
from moxie.multiclass import OutputCodeClassifier
from moxie.naive_bayes import GaussianNB, NumericDomain

var base = GaussianNB[NumericDomain[DType.int64]]()
_ = base.set_fit_request(sample_weight="training_weight")
var component = CalibratedNumericClassifierCV(base^, cv=GroupKFold(3))
_ = component.set_fit_request(sample_weight="calibration_weight")
var model = OutputCodeClassifier(component^, random_state=17)
var groups = {"groups": SplitLabels(group_ids)}
var weights = {
    "training_weight": train_weights.copy(),
    "calibration_weight": calibration_weights.copy(),
}
_ = model.fit(X, y, groups_metadata=groups, metadata=weights)
```

Every nonconstant code column receives the full groups in training-row order.
A component with `FitGroupsWeightRouter` can receive both dictionaries in one
call. Named `ColumnTable` inputs and parent pipelines use the same routes.
Direct calls reject unexpected metadata keys before fitting. Failed component
fits preserve the fitted model and its stored feature names. Grouped fits use
the configured integer seed or default stream.

Compile `tests/multiclass/test_output_code_grouped_fit.mojo` and pass its binary
to `tests/multiclass/output_code_grouped_fit_parity.py`. The comparison checks
exact class order, codebooks and predictions, and allows `1e-7` absolute error
for fitted child probabilities because the calibration solvers can stop at
slightly different parameter values.

## Named batch inputs

Pass a numeric `moxie.compose.ColumnTable[dtype]` to `fit`, `predict` or
`score`. Named fits accept the same routed metadata and caller-owned stream
as array fits. The wrapper stores the column names and gives each component
the numeric matrix in table order.

Table inference after a named fit requires the fitted names in the same order.
This check also applies when all code columns are constant. Scikit-learn
copies the names from its first fitted component when it exposes them and
delegates inference checks to the components, including constant predictors.

Array inference uses column positions and emits no feature-name warning.
A successful array refit clears the names. A failed fit preserves the earlier
names and fitted model.
Cloning returns an unfitted wrapper with no names.

## Scope and numerical differences

- Sparse inputs remain deferred. Fit metadata uses the typed group and
  sample-weight dictionaries described above. Unsupported types fail
  compilation and invalid targets raise.
- The input contract is a nonempty dense matrix, even if a component would
  accept another rank. Feature count is recorded from this matrix rather than
  conditionally delegated from the first component's attributes.
- `code_size` must be finite and positive and produce at least one estimator.
  Zero-width codebooks raise a clear `ValueError`; the reference currently
  reaches an `IndexError` for that case. Overflowing sizes also raise.
- Decoding follows sklearn's `euclidean_distances(Y, code_book_, squared=True)`
  expansion in Float64: `-2 y.c`, plus `||y||^2`, plus `||c||^2`, clipped at 0,
  first minimum wins. It needs no sample-by-class distance matrix and rejects
  distance overflow. The dot products are summed sequentially; sklearn's BLAS
  `gemm` may sum (and fuse) them in another order, so a mathematically exact
  tie between two codewords can still resolve differently. Tree components,
  whose probabilities are often 0, 0.5 or 1, produce such ties: in a seeded
  simulation of 60,000 tie-heavy rows the expanded form chose sklearn's class
  in 99.89% of rows (the direct sum of squared differences: 98.88%).
  `tests/multiclass/production_parity.py` accepts a different class only when
  the two codewords are tied in exact rational arithmetic.
- `fit` and parameter updates mutate in place; errors are Mojo `Error` values
  with descriptive prefixes. Python warnings, reflection, and dynamic dictionaries
  follow the [shared interface limitations](../interfaces.md).

## Native model files

Use the experimental [native serialization API](../serialization.md) with a
compile-time component schema. For example, a Float64 OutputCode model with a
MultinomialNB component and Int64 targets uses:

```mojo
from moxie.multiclass_serialization import OutputCodeClassifierSchema
from moxie.naive_bayes import NumericDomain
from moxie.naive_bayes_serialization import MultinomialNBSchema
from moxie.serialization import load_model, save_model

comptime Component = MultinomialNBSchema[NumericDomain[DType.int64]]
comptime Schema = OutputCodeClassifierSchema[Component.Model, Component]
var model = Schema.Model(Component.Model(alpha=0.5), random_state=42)
_ = model.fit(X, y)
save_model[Schema](model, "output-code.moxie")
var restored = load_model[Schema]("output-code.moxie")
```

The schema accepts fitted and unfitted models. It preserves the current
configuration, the ordered classes and feature names, the Float64 codebook,
and each learned or constant component. Loading rebuilds the label encoding
from the stored classes and restores learned state without a fit or random
draw. A borrowed random stream remains caller owned. Pass `dtype` to match the
feature array dtype, `label` for another supported numeric target dtype, or
`kind=StringLabels` for string targets. Supply the schema of the exact component
type, including its own feature and target types.

After assembling dependencies, build and run the scoped file contracts with:

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/multiclass \
  tests/multiclass/test_output_code_serialization.mojo -o builds/output_code_serialization
builds/output_code_serialization
mojo build -O1 --fp-mode=contract=off -I builds/deps \
  tests/multiclass/test_output_code_metadata.mojo -o builds/output_code_metadata
builds/reference-env/bin/python tests/multiclass/output_code_metadata_parity.py \
  builds/output_code_metadata --serialized-feature-names
```

The parity check uses pandas for named inputs. It compares restored Float32
and Float64 models with pinned scikit-learn, including ordered classes, exact
binary class counts, codebooks and predictions. Component probabilities use
`rtol=1e-12` and `atol=1e-14` for Float64 accumulation and rounding.

## Validation

`pixi run test` covers exact seeded codebooks, constant columns, duplicate-word
ties, global-stream advancement, repeat fits, cloning, parameter updates,
invalid inputs, weighted accuracy, failed-fit preservation and serial/parallel
agreement. Compile-failure tests check feature types and method availability.
The native contracts check that a borrowed stream overrides the configured
seed for one fit and that cloning preserves the seed.

`pixi run parity` compares against the pinned local `sklearn.multiclass` source
at revision `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
`tests/multiclass/output_code_parity.py` compares codebooks, sorted classes, constant flags,
component counts, predictions and unweighted scores exactly; weighted scores
allow 1e-15 absolute/relative error. It also compares every component confidence:
margin tolerance is 1e-12 relative and 1e-14 absolute (2e-6 relative for
Float32 regressor output rounding); probability tolerance is
5e-11 relative and 1e-14 absolute to cover the test fixture's Mojo `exp` rounding.
Cases include one through five classes, margin/probability/dual classifiers,
decision-enabled Float32/Float64 regressors and probability-enabled regressors,
compressed and expanded codes, integer and Float32/Float64 labels, column
targets, boundary seeds, an MT19937 twist, and successive default-stream fits.
These cases use twin test components. The separate
`production_parity.py --group output-code-stream` check uses Float32 and
Float64 `LogisticRegression` and compares two successive codebooks and the
next draw from a caller-owned stream against NumPy's mutable random state.
Build flags include `-O3 --fp-mode=contract=off`, as required by the shared
RNG contract.

The focused `test_output_code_metadata.mojo` runner and
`output_code_metadata_parity.py` compare weighted production fits with pinned
scikit-learn. They cover MultinomialNB list weights with Float32 and Float64
features and strided Float64 weights with a precomputed SVC through
`BinaryAdapter`. The SVC comparison gives sklearn a contiguous copy because
its libsvm binding rejects the strided weight vector. Checks cover requests
and aliases, fitted-state preservation, constant columns, native stream
advancement, class counts, codebooks, component scores and decoded predictions.

Pass `--target-warnings` to compare column and vector fits with MultinomialNB
in both feature dtypes. The runner compares the warning text, inner binary
class order, codebook and decoded predictions and checks probabilities within
the Float64 tolerance used for the weighted fits.

Pass `--feature-names` to the same parity script for the named-input checks.
This mode uses pandas in the reference environment. It compares named,
weighted and constant-column fits with Float32 and Float64 features, including
class order, weighted class counts and scores, codebooks, predictions and the
borrowed RNG position. The native driver also checks clone, failed-fit
preservation, array refits and schema validation for constant models.

## String labels

Select `kind=StringLabels` and pass shared `StringTarget` values. For example:

```mojo
from moxie.multiclass import OutputCodeClassifier, StringLabels, StringTarget

var model = OutputCodeClassifier[MyBinaryClassifier, kind=StringLabels](MyBinaryClassifier())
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

## Dense precomputed inputs

OutputCode forwards the full matrix to each nonconstant component during fit
and predict. It can therefore wrap a component that accepts precomputed kernels;
the component validates kernel shape and width. As in the pinned sklearn,
OutputCode **does not propagate the pairwise tag**: it does not implement
`PairwiseInput`, and `pairwise_input(model)` returns `False`. Callers must not
infer automatic pairwise slicing by an outer wrapper or cross-validation tool.
The pairwise parity suite checks this distinction and full-matrix forwarding.
