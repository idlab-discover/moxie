# Dense FeatureUnion

`moxie.pipeline.FeatureUnion` fits transformers on the same dense input and
concatenates their outputs in declaration order. Execution is pure Mojo over
NuMojo `NDArray[Float32/Float64]`. It implements the foundation
`UnsupervisedEstimator`, `FitTransformer`, and `TransformerMixin` traits, so it
can be used directly as a transformer in this family's `Pipeline` or another
FeatureUnion.

## Construct a union

Use `union_step` for existing estimators, `UnionSentinel` for passthrough/drop,
and `UnionPair` to combine heterogeneous branches:

```mojo
from moxie.pipeline import FeatureUnion, UnionPair, UnionSentinel, union_step
from moxie._pipeline import StepMode

# left and right are concrete transformers from their owning model families.
var branches = UnionPair(
    union_step[DType.float64]("left", left^),
    UnionPair(union_step[DType.float64]("right", right^),
              UnionSentinel("unused", StepMode.drop)),
)
var weights: Dict[String, Float64] = {"left": 0.5, "right": -2.0}
var combined = FeatureUnion(branches^, transformer_weights=weights^)
var training_features = combined.fit_transform(X, y.copy())
var test_features = combined.transform(X_test)
```

`union_step` and `UnionSentinel` default to Float64; select Float32 explicitly
for Float32 estimators. Every branch must have the same dtype and use
`NDArray[dtype]` for input and output. The target defaults to the same
`NDArray[dtype]` type. A single branch needs no pair.
Nest pairs for arbitrary arity: these pairs form one flattened branch list, so
names must be unique across the entire tree. Wrapping an actual FeatureUnion
inside `union_step` instead creates a nested estimator with its own names.

For a classifier pipeline, declare the common target with
`FeatureUnion[target_type=...]` or `make_union[target_type=...]`. Use the same
type on branches that learn from the labels and on the final classifier:

```mojo
from moxie.decomposition import PCA
from moxie.feature_selection import BuiltinScorer, SelectKBest, SelectionParameter
from moxie.pipeline import Pipeline, make_union
from moxie.svm import SVC

comptime Labels = List[Int]
var features = make_union[target_type=Labels](
    PCA(n_components=2),
    SelectKBest(BuiltinScorer[target_type=Labels]("f_classif"), k=SelectionParameter(1)),
)
var model = Pipeline(features^, SVC[Int](kernel="linear"))
_ = model.fit(X, y)
```

A branch with a matching target type receives the supplied target. An
unsupervised branch with a different target type, such as PCA in this example,
receives `None`. A frozen branch checks that its estimator is fitted and
transforms using that fitted state regardless of the union's target type.
Other supervised branches and branches exposing only `fit_transform`
require a compatible declared target type. When a nested
FeatureUnion contains a supervised branch, declare the compatible target on
both unions. See the [Iris gallery](../../notebooks/pipeline/plot_feature_union.ipynb)
for pinned scikit-learn comparisons through fitting and grid search.

The constructor preserves the reference options/defaults:
`n_jobs=None`, `transformer_weights=None`, `verbose=False`, and
`verbose_feature_names_out=True`. This implementation executes sequentially:
`n_jobs=None` and `1` are supported; other values raise explicitly. Verbose mode
prints branch progress, using a native log format. The statically typed branch
tree replaces Python's heterogeneous list of `(name, estimator)` tuples.

See [the runnable example](../../examples/feature_union.mojo), which concatenates
original and half-weighted features and uses the resulting union in a Pipeline
with the implemented DummyRegressor. Run:

```sh
pixi run build
./builds/feature_union_example
```

## Fitting, ownership and validation

Branches accept existing foundation traits; no change to their implementation
or `CompositionStep` conformance is required. They must implement transform and
either fit or fit_transform. `fit_transform` prefers `FitTransformer`; otherwise
it calls fit followed by transform. `fit` calls fit alone and does not perform a
transformation. A branch supporting only fit_transform works with fit_transform
but raises on fit, as in the reference. Supervised branches require a supplied
target; optional-target branches also accept `y=None`.

Every branch borrows the same input. Compatible branches borrow the same
target. Fitted state stays in the constituent estimators. Repeat and failed fits obey
those estimators' state rules; exceptions do not roll back earlier branches.
Output shape checks run after branch execution. Each active branch must return a
rank-2 array with the input row count. This explicitly enforces the family's
row-preservation contract; sklearn's concatenation only checks row agreement
among branch outputs. Input must also be rank 2; validation of finiteness,
nonempty training data and targets belongs to each estimator.

Weights multiply branch outputs, including passthrough, before concatenation.
Zero, negative, infinite and NaN weights are not implicitly removed or rejected.
Weight keys must be declared branch names, even for dropped branches. Unknown
keys, duplicate names, names containing `__`, and constructor-name collisions
raise before fitting. Configuration validation is eager at construction and
repeated before execution; sklearn defers some checks until fitting.

Passthrough contributes input columns. Drop contributes no columns and invokes
no estimator. Sentinels contain no estimator or learned array buffers. A
passthrough-only or all-dropped union is stateless for fitted checks. Other
unions delegate their fitted query to all active estimators; transform invokes
the child methods so stateless transformations remain possible before fit.

The output owns independent storage, including singleton and passthrough-only
unions. Strided input is accepted; no output aliases its input. Concatenation
uses the pinned NuMojo list operation; scalar weighting uses NuMojo arithmetic.
This is a correctness baseline, with no throughput or allocation-efficiency claim.

All-dropped output has shape `(n_samples, 0)` and the union's compile-time dtype.
**Mojo adaptation:** a Float32 union retains Float32 here, whereas the NumPy
reference defaults to Float64 for its all-dropped result. Active empty-column
outputs also retain the declared dtype. Zero rows/columns work where the child
transformers support them. The union forwards NaNs/infinities without imposing
its own finite-value restriction.

## Route transform copy requests

Configure a branch's transform request before wrapping it, then pass the
requested key to `transform`.

```mojo
_ = projection.set_transform_request(copy="projection_copy")
var combined = FeatureUnion(UnionPair(
    union_step("projection", FrozenEstimator(projection^)),
    UnionSentinel("raw"),
))
var result = combined.transform(X_test, metadata={"projection_copy": False})
```

Use `combined.fit_transform(X, y, metadata={"projection_copy": False})` to
route the same request during training. Training routes through nested
FeatureUnions and through branches that fit and then transform, including frozen
estimators. Fused branches still run their own `fit_transform`. A key requested
only by a fused branch's inference method is rejected during training.
Scikit-learn's router considers both methods and may raise later, such as
when its default `fit_transform` forwards a transform-only flag to `fit`.

The metadata argument is a `Dict[String, Bool]`. A key can serve several
branches. Inference also routes through sequential pipelines. Empty metadata
uses the ordinary method. Unknown keys and supplied `copy` values with an
unset request raise before any branch runs or fits.

Each mutable-only branch that receives an explicit flag gets an independent
workspace. Both `True` and `False` reach the child. The caller's array, the
backing buffer of a strided view, and the input values seen by sibling branches
are preserved. A workspace copy retains the input layout and may copy the full
backing buffer. In scikit-learn, a branch that mutates its input with
`copy=False` can also change what the next branch sees when the union runs
sequentially.

## Route sample weights during fitting

Use `fit(X, metadata={"scale_weight": weights})` to fit a union without
computing training projections. A direct branch can accept these weights if
it implements `WeightedUnsupervisedEstimator` and `FitMetadataRequestProvider`
and its fit weight has the union's array dtype. This also applies to branches
inside nested FeatureUnions. The union validates all supplied keys before
fitting. An omitted or declined request uses ordinary fit. A supplied
`sample_weight` under an unset request raises. Use an alias to send distinct
weights to different branches.

The union discovers requests separately for `fit` and `fit_transform`.
Ordinary fit never invokes a training transform. A branch that exposes
weights only through a training-transform capability can receive them
through `fit_transform`.

### Route sample weights during training projections

Set a branch's fit request before constructing the union. Pass its alias
in `metadata` as a rank-one `NDArray` with the union's dtype. Use
`copy_metadata` for Boolean flags when the same call carries both kinds of
metadata.

```mojo
var scaler = StandardScaler()
_ = scaler.set_fit_request(sample_weight="scale_weight")
var combined = FeatureUnion(UnionPair(
    union_step("scale", scaler^),
    union_step("projection", FrozenEstimator(projection^)),
))
var features = combined.fit_transform(
    X, metadata={"scale_weight": weights}, copy_metadata={"projection_copy": False},
)
```

This applies to branches such as StandardScaler and nested FeatureUnions
with the same weight dtype. Distinct aliases let branches use different
weights. An alias can also serve multiple branches. The union validates
both dictionaries before fitting any branch. When the union is a Pipeline
prefix, pass the dictionaries to the outer training call. The same requests
are used by the pipeline's `fit` because it trains the prefix with
`fit_transform`.

## Configuration, cloning and names

`get_params(deep=True)` returns `FeatureUnionParams` with all constructor options
and a typed recursive `transformer_list` record. `deep` is forwarded to each
estimator; the record shape remains fixed for `deep=False`. `set_params` validates
all proposed names and weight keys first, then updates child configuration in
order. It is not transactional on errors raised by a child. Returned records
and weight dictionaries own their values.

```mojo
var params = combined.get_params()
params.transformer_list.first.estimator = left_params
combined.set_params(params)
```

Access actual children through the typed tree, for example
`combined.transformer_list.first.estimator`. Replacing that field with a
same-type instance preserves the replacement's state. Replacing a branch with
a different estimator or sentinel type constructs a new union type. A sentinel's
`UnionSentinelParams.mode` can switch between passthrough and drop. Native
heterogeneous dictionary lookup and `step__parameter` keyword routing are not
implemented. `clone(combined)` recursively calls constituent clone hooks to
copy configuration. Stateless and frozen clone exceptions retain their own
semantics.

When every branch is copyable, `combined.copy()` copies configuration and
fitted state through the branches' copy constructors. A copyable
`FeatureUnion` can be used as a [ColumnTransformer component](../compose/columns/api.md),
including inside a transformer-only pipeline.

`get_feature_names_out(input_features=None)` prefixes branch output names when
`verbose_feature_names_out=True`. Without prefixes, duplicate output names
raise. Drop contributes no names. Passthrough uses explicit input names, or
`x0`, `x1`, ... after fit. With no active branches, the default prefixed form
returns an empty list; the unprefixed form raises, matching the reference.

Existing estimators opt into the shared `UnionFeatureNames` trait to
forward names; otherwise name requests raise an explicit AttributeError-style
error. Its method signature is:
`get_feature_names_out(self, input_features: Optional[List[String]] = None)
raises -> List[String]`.

`n_features_in_()` is a native method, delegating to the **first declared**
branch, not the first active one. Estimators opt into `UnionInputFeatures` with
`n_features_in_(self) raises -> Int`, or implement the shared
`InputFeatureCount.get_n_features_in` contract. `ColumnTransformer` supports
feature names and counts directly in a union. No duplicate feature-count state is stored
in the union. `FeatureUnion.get_n_features_in()` exposes the same query through
`InputFeatureCount`, including when a union is wrapped by `FrozenEstimator`.
A first dropped branch, an unfitted passthrough, or an estimator
without this capability raises. The method form and optional capability traits
are explicit Mojo adaptations; a family may provide a thin forwarding adapter.
Dense arrays carry no string column metadata, so `feature_names_in_` is absent.

## Scope and evidence

Run `pixi run test` and `pixi run parity`. Native tests cover both dtypes,
fit-vs-fit_transform dispatch, optional targets, forwarding of string labels
through nested unions, cloning, parameter ownership, refits and failures,
feature names/counts, recursive and nested unions, invalid names/weights/shapes,
zero dimensions, strided inputs, and output independence.
Negative compilation checks reject prediction, missing transform capability,
and incompatible dtypes. Both isolated consumer namespaces execute a union.
The runnable example and integration tests combine FeatureUnion, Pipeline and
the real DummyRegressor; numerical fixture transformers are explicitly test probes.

The parity driver executes FeatureUnion from local scikit-learn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`, using the locked support wheel only
for surrounding utilities/base classes. It compares 54 matrix cases, 10 dispatch
and state cases, and output names. The weighted fit/refit cases also execute
StandardScaler from the pinned checkout and check alias routing in a nested
union. Float32 rtol/atol is `2e-6`, Float64 `1e-12`,
allowing scalar-weight rounding and decimal output conversion on bounded fixtures;
shapes and state are exact. NaN/Inf classifications must agree. The all-drop dtype
adaptation is checked explicitly. Source hashes/results are recorded under
ignored `builds/union-parity.json`.

Sparse inputs/outputs, mixed-dtype promotion, pandas/polars output, Python
reflection, dynamic heterogeneous indexing, arbitrary metadata beyond
the documented copy and sample-weight requests, serialization, and parallel
scheduling remain unsupported.
Unsupported methods such as `set_output` and `get_metadata_routing` are absent;
extra arguments fail at compile time. `make_union` accepts one to three
transformers (see [factories](sequential.md#factories)). `named_transformers`
and `union[name]` lookup are absent; use the typed tree. This implementation does not claim complete sklearn parity.
