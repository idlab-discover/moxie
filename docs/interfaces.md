# Estimator interfaces

## Reference and scope

The reference is the local scikit-learn 1.10.dev0 checkout at
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. Current Mojo
contracts follow that reference; they do not establish complete scikit-learn
compatibility or a universal array ABI.
Dense Covariance, Dummy, Compose, Pipeline, Preprocessing, and Frozen estimators are implemented; see the
[Covariance API](../families/covariance/docs/api-surface.md), [Dummy API](dummy/api.md), [Compose scope](compose/scope.md),
[Pipeline API](pipeline/sequential.md),
[Preprocessing API](../families/preprocessing/docs/api.md), and
[Frozen API](frozen/api.md).

The primary source contracts are `sklearn/base.py`,
`doc/developers/develop.rst`, `doc/glossary.rst`,
`sklearn/utils/validation.py`, and `sklearn/utils/estimator_checks.py`.
Family docs identify more specific sources. Consult the local checkout at the
recorded revision when adding algorithms; upstream main may have changed.

## Shared contract

| Capability | Mojo trait | Required behavior |
| --- | --- | --- |
| Configuration and clone | `BaseEstimator` | Constructor parameters only; clone is unfitted |
| Associated types | `InputEstimator`, `TargetEstimator`, `TransformEstimator`, `SampleWeightEstimator` | Declare `Input`, `Target`, `Transformed` and supervised `SampleWeight` once; training and transform traits inherit them, so a type conforming to several has one of each |
| Supervised fit | `SupervisedEstimator` | `fit(X, y)` mutates learned state |
| Unsupervised fit | `UnsupervisedEstimator` | `fit(X, y=None)` accepts ignored target |
| Prediction | `Predictor` | `predict(X)` preserves row order |
| Pairwise input | `moxie.multiclass.PairwiseInput` | Query the current configuration to determine whether CV must slice both axes |
| Classification | `ClassifierMixin` | `score(X, y, sample_weight=None)` is accuracy |
| Ordered classes | `ClassifierClasses` | `get_classes()` returns the fitted class order as an owned value in the estimator's target representation. |
| Numeric label selection | `NumericClassifierClasses` | Extends `ClassifierClasses` with `ClassLabelDType`, the scalar type used to select a label. |
| Regression | `RegressorMixin` | Default score semantics are R2 |
| Probability | `ProbabilityPredictor`, `LogProbabilityPredictor` | Columns follow `classes_`; rows normalize |
| Decision values | `DecisionFunction` | Shape/sign follow the individual estimator |
| Feature importances | `FeatureImportancesProvider` | `get_feature_importances()` returns an owned copy of the fitted importances in input feature order and raises before fit. The estimator declares the result type. |
| Transformation | `TransformerMixin`, `FitTransformer`, `InverseTransformer` | Independently opt into each capability |
| Weighted fit and transform | `WeightedFitTransformer` | Fit with a typed `sample_weight` argument and return transformed training rows |
| Labeled inference | `LabeledTransform` | Return the estimator's statically typed labeled result from `transform_table` |
| Labeled training output | `LabeledTransformer` | Extend `LabeledTransform` with `fit_transform_table` |
| Selected inference container | `TransformOutputProvider` | Return the currently selected container from `transform_output` |
| Configurable transformation output | `ConfigurableTransformOutput` | Extend `TransformOutputProvider` with `set_output` and `fit_transform_output` |
| Training labels | `FitPredictor` | `fit_predict(X, y=None)` labels the training rows |
| Cluster identity | `ClusterIdentity` | `moxie.base.is_clusterer(estimator)` recognizes this trait independently of fitted state |
| Clustering | `ClusterMixin` | Includes `ClusterIdentity` and requires `fit_predict`; unseen-data prediction is separate |
| Unsupervised scoring | `UnsupervisedScorer` | `score(X, y=None)` applies the estimator's aggregation |
| Weighted unsupervised scoring | `WeightedUnsupervisedScorer` | `score(X, y=None, sample_weight=...)` accepts a keyword weight in the estimator's `ScoreWeight` type. Explicit `None` uses uniform weights. |
| Density | `DensityMixin` | `score_samples`; `score` aggregation follows the estimator |
| Outliers | `OutlierMixin` | +1 inliers, -1 outliers; zero decision boundary |
| Weighted fit | `WeightedSupervisedEstimator` | Explicit opt-in overload |
| Weighted unsupervised fit | `WeightedUnsupervisedEstimator` | `fit(X, sample_weight=...)` with an estimator-specific weight type |
| Incremental learning | `IncrementalClassifier`, `IncrementalRegressor`, `IncrementalTransformer` | Preserve state according to estimator rules |
| Weighted regressor updates | `WeightedIncrementalRegressor` | Explicit `partial_fit(X, y, sample_weight=...)` overload |
| Weighted classifier updates | `WeightedIncrementalClassifier` | Explicit `partial_fit(X, y, classes, sample_weight=...)` overload |

Input, target, prediction, probability, and other result types are associated
Mojo types. They may represent dense or sparse arrays, multiple outputs,
non-numeric labels, or structured results. The baseline deliberately does not
choose their storage, dtype, ownership layout, or numerical backend. Concrete
estimators must document shapes and validate their supported inputs. Traits
check signatures; behavioral parity still requires algorithm-specific tests.

Estimators with configuration-dependent probability methods implement
`ProbabilityAvailability` from `moxie.base`. Its `has_predict_proba()`
query reports whether the current configuration enables the method, including
before fit. Automatic response selection can query it without invoking
inference. Estimators providing `ProbabilityPredictor` alone have a
statically available probability method. A composition that forwards a
conditionally available method can expose the same query for its active child.

Constructor names/defaults and learned public names such as `classes_`, `coef_`,
`intercept_`, and `n_features_in_` follow scikit-learn. Algorithms expose these
attributes themselves; traits cannot enforce runtime fields.

`moxie.utils.validation` is the one fitted-state and input-validation
vocabulary, mirroring `sklearn.utils.validation`. `FittedState` holds
`n_features_in_` and optional `feature_names_in_`; `record_fit` replaces both
(call it after the input is validated) and `reset` clears them. Its checks take
the owning estimator type for the message and raise `NotFittedError` before
fit: `check_n_features[E]` (`_check_n_features`), `check_feature_names[E]`
(`_check_feature_names`), `check_input[E]` (both, as `validate_data` with
`reset=False`) and `feature_names_in[E]` (`_check_feature_names_in`). Free
functions cover the same checks for estimators that store the attributes
differently, plus `check_is_fitted`, `not_fitted_error[E]`, `check_2d[E]` (the
`check_array` rank check), `check_array_shape[E]` (the `check_array` minimums),
`check_consistent_length` and `check_feature_names_length` (explicit fit-time
names, Moxie's stand-in for DataFrame columns). `estimator_name[E]`
is `type(estimator).__name__`: the struct name, or `EstimatorClassName.name()`.
The same module holds the optional metadata traits `FeatureNamesOut`,
`InputFeatureCount` and `EstimatorClassName` that generic compositions dispatch on.

Density scoring is estimator-specific: `KernelDensity.score` sums sample log
likelihoods, while mixture models average them. Their common trait must not
change that distinction.

`ScoreMetadataRequestProvider` in `moxie.metadata_routing` exposes an owned
snapshot of the score-weight request through `get_score_request()`. Weighted
unsupervised estimators can implement this trait alongside their existing
fit request provider. Optional-target pipelines forward the terminal
request through nested stages.

Normal fit replaces learned state. `partial_fit` and `warm_start` are separate,
explicit capabilities. Inference must reject unfitted state unless the original
estimator is stateless. A parameter copy contains no fitted buffers. Clone must
recursively clone nested estimators instead of copying their learned state.
Explicit reference exceptions such as `FrozenEstimator` preserve fitted state
through their own `__sklearn_clone__` implementation.

## Fit warnings

Estimators that opt in expose `fit_warnings: List[FitWarning]`. Import
`FitWarning` from `moxie.warnings`. Its `category` is the reference warning
class name and its `message` is the warning text. The list starts empty, and
each successful fit replaces it with that fit's warnings in occurrence order.
A failed fit preserves the previous record. A fitted copy owns its own list,
and an unfitted clone starts with an empty list.

Callers read the records on the estimator, including the fitted child in a
composition. The contract uses per-estimator records in place of Python's
process-wide warning filters and emission.

## Explicit Mojo differences

- `fit`, `set_params`, and `partial_fit` mutate in place and return a mutable
  borrow of the original estimator. Concrete and shared-trait calls support
  `model.set_params(params).fit(X, y).predict(X)`. Standalone mutation calls
  remain valid; write `_ = model.fit(X, y)` to explicitly discard the borrow.
  `fit_transform` and `fit_predict` still return transformed data and predictions.
  Clone remains a separate operation with each estimator's existing semantics.
- `get_params(deep=True)` returns an estimator-specific typed `Params` record
  or mapping. `set_params(params)` accepts that same type. Concrete estimators
  should also provide named keyword overloads for familiar partial updates.
  Dynamic heterogeneous dictionaries, arbitrary `**kwargs`, and nested
  `component__parameter` string routing are not implemented. A meta-estimator
  must define how its typed configuration represents nested updates and honor
  deep traversal; the base trait alone does not supply it. `Params` is
  `Copyable & Deinitable`, so meta-estimators need no struct-level `where`
  clause on their components' records.
- Errors are Mojo `Error` values whose text is the Python exception class,
  `": "`, then scikit-learn's message (`"NotFittedError: This KMeans instance is
  not fitted yet. ..."`, `"ValueError: X has 2 features, but KMeans is expecting
  3 features as input."`). Where scikit-learn names the class, Moxie uses
  `estimator_name[E]`. scikit-learn's feature-name *warnings* (names at fit but
  not at predict, or the reverse) have no native channel; those inputs are
  accepted silently. `check_feature_names_in(..., generate_names=False)` returns
  an empty list where scikit-learn returns `None`. `check_2d` omits the
  `array=...` dump from scikit-learn's "Expected 2D array" message. Tests
  assert the prefix plus scikit-learn's wording.
- Optional capabilities are compile-time traits. A concrete algorithm must
  additionally enforce configuration-dependent availability (SVC probability,
  LOF novelty, solver-dependent transforms, etc.).
- The weighted-fit trait requires an explicit `sample_weight` value on its
  overload. Score accepts optional weights. Each weighted incremental trait
  independently specifies its `PartialFitWeight` type. Concrete
  algorithms define the accepted weights and any extra fit arguments.
  Trait-generic callers can forward an explicit `Optional[E.Classes]` for
  later batches when using the locked compiler.
- Mojo 1.2.0 compiler defects with workarounds in source (re-test on each
  toolchain bump): a parametric `comptime` alias whose value is used as a
  parameter evaluates `Generic[param] == T` (for example
  `List[L] == List[Float64]`) as False, so `NumericListTarget[List[L]].dtype`
  reached through an alias is wrong; aliases call the compile-time function
  `numeric_list_dtype` instead. Do not apply that rewrite to aliases used in
  `where` clauses: the constraint solver cannot evaluate function calls, and
  the alias forms there behave correctly. At `-O3`, a write in a `for ... else:` block
  indexed by the outer loop variable is dropped; use a flag instead of
  `for`/`else`. `FrozenEstimator[A[D, dtype]]` and `FrozenEstimator[B[D,
  dtype]]` overloads are rejected as identical signatures, so one generic
  frozen `adapt_classifier` overload serves them. `Variant` is not usable with
  `match`; dispatch on it with `isa`.
- Python reflection, rich repr, pandas output, automatic metadata forwarding,
  full sklearn tags, and Python bindings are outside this scaffold. They must
  be designed and tested before claiming compatibility with those facilities.

## Sample-weight requests

`moxie.metadata_routing` provides `SampleWeightRequest` for one method and
`FitScoreMetadataRequest` for independent fit and score requests. A parent
can use `requested_name()` to discover the incoming key and `route(metadata)`
to resolve a weight value from a homogeneous `Dict[String, T]`. The parent
owns validation of the supplied keys across all children. An unset request
raises `UnsetMetadataPassedError` when it receives `sample_weight`; an explicit
`False` request declines it. An alias must be an ASCII identifier. Passing
the standard name as an alias is equivalent to `True`.

An estimator can opt into `FitScoreMetadataRequestProvider` from
`moxie.metadata_routing` to expose both requests to a generic parent via
`get_metadata_routing()`. The method returns an independently owned snapshot
and can be called before fit. Isotonic regression implements this trait for
both dtypes. A parent also needs the corresponding weighted fit or score
capability to forward a resolved value.

Estimators with a fit-only request can opt into `FitMetadataRequestProvider`
from the same module. Its `get_metadata_routing()` returns an independently
owned `SampleWeightRequest` before or after fit. OneClassSVM, KernelDensity and
StandardScaler implement this trait. KernelDensity and StandardScaler implement
`WeightedUnsupervisedEstimator` from `moxie.base`, which exposes
`fit(X, sample_weight=...)`. StandardScaler also implements
`WeightedFitTransformer` for weighted training transforms.
`FrozenEstimator` preserves this weighted fit capability and checks fitted
state without using the weight.

A final estimator can implement `FitPredictWeightRequestProvider` to accept
weights in `fit_predict` using the same request exposed by
`FitMetadataRequestProvider`. The pipeline calls the weighted overload when
that request resolves to a supplied value. DBSCAN, KMeans, MiniBatchKMeans,
and BisectingKMeans implement this capability and also accept routed weights
in `fit` through `WeightedUnsupervisedEstimator`.

`PartialFitMetadataRequestProvider.get_partial_fit_request()` returns an owned
`SampleWeightRequest` for incremental updates. Parents can resolve it with
the same `route(metadata)` method and forward the value using
`WeightedIncrementalClassifier`.

`PartialFitClassesRequestProvider.get_partial_fit_classes_request()` returns an
owned `ClassesRequest` with the same request states and `route(metadata)`
interface. Its standard key is `classes`. A parent resolves the class
declaration in the child's `Classes` type and forwards it to the child's
`partial_fit`. Mojo dictionaries have a single value type, so a parent can
resolve classes and weights from separate typed dictionaries. A caller can
also pass `classes` explicitly to a direct estimator call.

A supervised meta-estimator that routes weights separately to itself and its
children can implement `FitWeightRouter`. Its `get_fit_weight_requests()`
returns owned snapshots for all consumers. A parent checks the combined
request list and rejects unused keys and unset requests before fitting.
`fit_with_routed_weights` borrows that validated dictionary. The child reads
only its own requested keys and validates their values. Pipeline implements
the router when its fit metadata weight type is copyable. Its request list
includes the prefix and terminal consumers, including those in nested
predictive pipelines.

A training transformer can implement `FitTransformWeightRouter` to expose
multiple requests through `get_fit_weight_requests()` and consume a
parent-validated dictionary in `fit_transform_with_routed_weights`. The
supervised Pipeline discovers this capability on its prefix. The transformer
uses only its own requests, so the dictionary can also carry weights for
other steps. The dictionary's value type must match the prefix's copyable
`FitMetadataWeight` type. ColumnTransformer, its named-table adapter, and
IterativeImputer with a routing-capable regressor implement this contract.

A transformer whose ordinary unsupervised `fit` accepts the same requests
can also implement `UnsupervisedFitWeightRouter`. When it is the terminal
step, `TransformerPipeline.fit` forwards the validated dictionary to
`fit_with_routed_weights`. IterativeImputer implements this capability.

A training transformer that supports both native labeled and runtime-selected
outputs can expose `FitTransformProjectionWeightRouter`. Its projection
methods accept the same parent-validated weights as
`fit_transform_with_routed_weights` and wrap the result of that training call.
TransformerPipeline uses this capability for its terminal projection, including
inside nested pipelines. IterativeImputer implements it so posterior sampling
advances once for the training result.

## Training transform group requests

`FitTransformGroupsRequestProvider` from `moxie.metadata_routing` exposes an
owned `GroupsRequest` through `get_fit_transform_groups_request()`. A parent
validates supplied keys across its consumers, resolves the request from
`Dict[String, E.FitTransformGroups]` with `route(metadata)`, and forwards the
value through the keyword-only `groups` argument to `fit_transform`.
`TargetEncoder` uses `SplitLabels` for the groups type. A supervised Pipeline
with a groups-provider prefix and matching target types takes the dictionary
as `groups_metadata` during `fit`, `fit_transform`, `fit_transform_table`, and
`fit_transform_output`. A transformer-final supervised Pipeline also exposes
its prefix's request to its parent and forwards the resolved groups during
the training transform. This lets a parent route through nested prefixes
using the original metadata key. All four methods also route the typed
dictionary to training prefixes inside a nested final Pipeline. The
outermost call validates the supplied keys across those consumers before
fitting. Nested calls borrow the validated dictionary and each provider
resolves its own request from it.

A transformer-only pipeline with a group-routing prefix or final step
accepts `groups_metadata` in its training projection methods. A prefix's
target type must match the pipeline's target type. The pipeline validates
requests through nested steps before training and passes the dense
cross-fitted prefix values to the final step. That step determines the dense,
labeled, or configured result. The table adapter for ColumnTransformer
implements all three projections.

`FitGroupsRequestProvider` exposes the corresponding capability for a terminal
supervised fit. Its `get_fit_groups_request()` returns one owned
`GroupsRequest`. A parent that resolves a value calls `fit_with_groups` with
the keyword-only `groups` argument. Without a resolved value it calls ordinary
`fit`. Supervised Pipeline includes terminal requests in the same
`groups_metadata` validation as prefix requests, including inside nested final
pipelines. The parent and its group consumers agree on a single metadata value
type. Calibration uses `SplitLabels` and derives its request from its current
CV splitter.

A terminal that consumes groups and routed weights together implements
`FitGroupsWeightRouter`. This combines the `FitGroupsRequestProvider` and
`FitWeightRouter` contracts. The parent resolves the optional groups and
forwards them alongside the validated weight dictionary. Supervised Pipeline
exposes this route as `fit(X, y, groups_metadata=..., metadata=...)` and
validates both dictionaries before fitting. It routes through nested final
pipelines. A nested supervised Pipeline or native table ColumnTransformer
adapter can consume both dictionaries as a training prefix.

The same two dictionaries can route groups and sample weights to distinct
training transforms before a terminal estimator. A transformer-final
supervised Pipeline exposes the joint route on dense `fit_transform` when
the participating steps support these training operations. Group requests
and weight aliases are checked before fitting any step.

## Transform copy requests

`TransformCopyRequestProvider` extends `TransformerMixin` with an owned
`get_transform_request()` snapshot and `transform(X, copy=...)` overload.
A parent resolves the request from a `Dict[String, Bool]` and forwards the
result as `Optional[Bool]`. Both Boolean values are present metadata. The
child's transform contract determines how it handles copying and ownership.
StandardScaler implements this capability.

`TransformOutputCopyRequest` and `TransformTableCopyRequest` extend that
borrowed-input contract with keyword-only `copy` overloads for
`transform_output` and `transform_table`, respectively. The corresponding
`Provider` traits also require the training output traits.
StandardScaler implements both and returns an owned result for either flag.

`MutableTransformCopyRequestProvider` exposes the same request snapshot with a
keyword-only `transform(X, copy=...)` overload that borrows X mutably. An
explicit `False` may let the child modify X. The ordinary `transform(X)`
still borrows X immutably. PLSRegression, PLSCanonical, CCA and their
`TableProjection` wrappers implement this capability.

`MutableTransformOutputCopyRequest` and `MutableTransformTableCopyRequest`
extend the mutable-input contract to the selected and labeled output
overloads. The corresponding `Provider` traits also require the training
output traits. PLSRegression, PLSCanonical and CCA implement both.

## Inverse transform copy requests

`InverseTransformCopyRequestProvider` extends `InverseTransformer` with
`get_inverse_transform_request()` and `inverse_transform(X, copy=...)`.
The getter returns an owned request snapshot. A parent can resolve it with
`route(metadata)` on a `Dict[String, Bool]` and forward the resulting
`Optional[Bool]`. The overload borrows its input immutably. StandardScaler
implements the trait and returns an owned array for either flag value.

## Predict copy requests

`PredictCopyRequestProvider` extends `Predictor` with
`get_predict_request()` and `predict(X, copy=...)`. The getter returns an
owned request snapshot. Resolve its key with `route(metadata)` on a
`Dict[String, Bool]` and pass the resulting `Optional[Bool]` to the keyword
overload. That overload takes mutable input because the child can modify it
when the flag is `False`. The ordinary `predict(X)` borrows its input
immutably. PLSRegression, PLSCanonical and CCA implement the provider.

## Estimator tags

Estimators can opt into `EstimatorTagsProvider` from `moxie.base`. Call
`get_tags(estimator)` to obtain a typed value snapshot from
`estimator.__sklearn_tags__()`. Tags can describe configuration-dependent
capabilities and can be queried before fit. The native record covers
`input_tags.one_d_array`, `input_tags.two_d_array` and the `_skip_test` flag,
which defaults to `False`. The optional `target_tags` member contains a
`TargetTags` value with `required`, `single_output`, and `multi_output`.
Providers that omit target tags return `None` for that member. The
two-dimensional input tag describes general two-dimensional input support.
Each family documents its estimator-specific shape exceptions.

## Fluent implementation convention

Use an explicit mutable origin for the receiver and immutable references for
the mutation inputs in both the trait and its implementations:

```mojo
def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
    ref[origin] self,
    ref[x_origin] X: Self.Input,
    ref[y_origin] y: Self.Target,
) raises -> ref[self] Self:
    self._fit(X, y)
    return self
```

Use the same convention for `set_params(params)`, unsupervised `fit`, weighted
`fit`, and all supported `partial_fit` overloads. Give required inputs separate
immutable origins; keep optional inputs as ordinary `Optional` arguments so
callers can omit them. Keep keyword weights, defaults, and validation unchanged.
The result borrows `self`; do not return a copy or transfer it with `^`. Callers need a mutable estimator. The
borrow adds no model copy or allocation; runtime cost has not been benchmarked.
A raising mutation yields no result and preserves the estimator's existing
failure-state rules; a chain is not a transaction and does not undo earlier calls.

Explicit immutable input references avoid a conversion-thunk failure
("cannot implicitly convert 'T' value to 'ref[_] T' in synthesized conversion
thunk call") when an associated type is register-passable (such as `Int`). This
was re-tested on Mojo 1.2.0: by-value `X: Self.Input` with a `ref[self] Self`
result still fails, the named-origin form compiles, and so does an optional
`sample_weight: Optional[Self.SampleWeight] = None` with that receiver.
Data-returning `mut self` methods (`fit_transform`) are unaffected. Preserve
these input conventions when implementing shared traits. Named immutable
origins allow generic composition to forward borrowed inputs. Never use an
any-origin; inferred references on omitted optional arguments can crash the
compiler.

This is a source migration: a `None`-returning implementation no longer satisfies
these traits. Families must migrate every matching overload together with their
shared Moxie source, including test estimators and generic consumers. Keep
family-owned methods in their owner; no alternative family contract is needed.
For KernelRidge, migrate its typed and mapping `set_params`, all `fit` overloads
(including weighted and feature-name variants), and use the same borrowed
receiver/result on its request setters. Update standalone calls to discard
results, then run its Float32/Float64 direct and generic chaining tests and
existing parity checks against the assembled current Moxie sources.

## Validation and extension

Run `pixi run build`, `pixi run test`, and `pixi run start`. Tests cover generic
trait dispatch, parameter ownership, unfitted clone behavior, fitted-state
checks, repeated fitting, mismatched targets, and changed feature counts.
`tests/test_fluent.mojo` covers scalar and array inputs, concrete and generic
chaining, weighted/incremental updates, and composition. Compile-failure probes
reject mutation through immutable receivers and escaping local borrows.
Family tests compile concrete probes for their additional required methods;
probes raise instead of fabricating algorithm results.

Keep generic contracts small. Require a capability only when every estimator
represented by that trait actually provides it. Add optional traits for real
variation rather than methods that raise on most algorithms.

Mojo language references: [traits](https://mojolang.org/docs/manual/traits/)
and [reference lifetimes](https://mojolang.org/docs/manual/values/lifetimes/).

Experimental native persistence is an opt-in `ModelSchema` adapter, separate
from estimator traits; see [serialization](serialization.md). It does not imply
Python pickle compatibility or automatic persistence for existing families.

Dense [kernel approximation](kernel_approximation/README.md) is implemented with
its documented native adaptations and exclusions.

Dense [discriminant analysis](discriminant_analysis/README.md) provides LDA and
QDA with current fluent fit/set-params contracts, native covariance-estimator
adapters, and the documented Python-specific exclusions.

[Isotonic regression](isotonic/README.md) is owned by Moxie, with Float32/Float64 NDArray and List inputs.
The retired isotonic sibling is not a build dependency.

[Random projection](random_projection/README.md) is owned by Moxie, including Gaussian and sparse
projections with Float32/Float64 dense and CSR storage. The retired sibling
is not a build dependency.

[Naive Bayes](naive_bayes/README.md) is owned by Moxie core, with all five dense
classifiers, List/NDArray inputs and typed labels. The retired sibling is not a
build dependency.

[Multiclass classifiers](multiclass/README.md) are owned by Moxie core, including OvR, OvO,
and OutputCode with dense numeric/string labels and their documented optional
capabilities. The retired multiclass sibling is not a build dependency.

[Multioutput estimators](multioutput/README.md) are owned by Moxie core, including independent
classification/regression and both chain types. The retired sibling is not a build
dependency.

[Calibration](calibration/README.md) is owned by Moxie core, including all three calibration
methods, curves and native SVG displays. Its retired sibling is not a build
dependency.

[Gaussian processes](gaussian_process/README.md) now live in `src/moxie/gaussian_process/`,
including dense regression, classification and kernels.
The retired sibling is not a build dependency; the dedicated GP linalg worktree
and external optimizer remain explicit numerical dependencies.

[Cross decomposition](cross_decomposition/README.md) is owned by Moxie core,
including PLSRegression, PLSCanonical, CCA and PLSSVD with dense Float32/Float64
inputs and current fluent mutation contracts. Its retired sibling is not a
build dependency.

[Mixture models](mixture/README.md) are owned by Moxie core. GaussianMixture and
BayesianGaussianMixture share their EM lifecycle and Gaussian kernels.
The dedicated mixture linalg worktree remains an explicit numerical dependency.

[Model selection](../families/model_selection/README.md) is owned by Moxie.
Its typed adapters cover dense serial CV, search and incremental learning curves.
[Threshold tuning](../families/model_selection/docs/tuned-threshold.md) supports
dense binary classifiers. Successive halving remains unsupported.

[Linear models](../families/linear_model/README.md) are owned by Moxie, with the
supported dense LinearRegression, Ridge/RidgeClassifier, ElasticNet/Lasso and
BayesianRidge contracts. The standalone checkout is not a build dependency;
remaining dense algorithms and sparse support are explicitly unfinished.

[Neighbors](../families/neighbors/README.md) is owned by Moxie, including its dense estimators, NCA,
query engine and spatial trees. The typed estimator and spatial-tree query
records retain the feature dtype for distances. Spatial trees also retain that
dtype for fitted data and bounds. The pinned scikit-learn public queries and
tree storage use Float64. Both Moxie trees return Float64 kernel densities,
including in log space. Sparse graph APIs remain deferred.

[Imputation](../families/impute/README.md) is owned by Moxie, including dense simple, integer,
string and KNN imputers, numeric/string indicators, and dense deterministic and
posterior IterativeImputer. The standalone checkout is not a build dependency.

[Ensemble](../families/ensemble/README.md) is owned by Moxie, including the four
dense RandomForest/ExtraTrees estimators and shared forest engine. Other ensemble
estimators remain explicit declarations; sparse input and decision paths are deferred.
The retired ensemble checkout is not a build dependency.

[Decomposition](../families/decomposition/docs/api-surface.md) is owned by Moxie,
including dense SVD, sparse coding, dictionary learning and SparsePCA. The
standalone checkout is not a build dependency.

[Clustering](../families/cluster/README.md) is owned by Moxie, including the documented
dense affinity, centroid, density, linkage and Birch implementations. Spectral
clustering, biclustering and sparse inputs remain deferred.

[SVM estimators](../families/svm/README.md) are owned by Moxie, including all seven
dense estimators, l1_min_c and both native engines. LinearSVC and LinearSVR
support [native model files](../families/svm/algorithms/linear/docs/api.md#native-model-files).
The [family scope](../families/svm/docs/scope.md) lists supported capabilities
and exclusions.

[Neural networks](../families/neural_network/README.md) are owned by Moxie, with a
dense BernoulliRBM subset and ordinary and incremental dense MLP training.
See the family scope for supported solver and lifecycle contracts.

[Semi-supervised learning](../families/semi_supervised/README.md) is owned by Moxie,
including dense LabelPropagation, LabelSpreading and SelfTrainingClassifier.
Sparse inputs and KNN graphs remain deferred. The retired standalone checkout
is not a build dependency.

[Manifold](../families/manifold/README.md) is owned by Moxie, including ClassicalMDS,
trustworthiness and dense exchange helpers. Other manifold algorithms remain
explicit unsupported declarations. The standalone checkout is not a build dependency.

[Feature extraction](../families/feature_extraction/README.md) is owned by Moxie,
including dense dictionary and text vectorization, TF-IDF weighting, Unicode
accent stripping, image patches and dense graphs. Hashing and complex or
extended dictionary dtypes remain unfinished. Sparse output is
deferred. The standalone checkout is not a build dependency.
