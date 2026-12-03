# Estimator interfaces

Moxie ports scikit-learn's estimator contract to typed Mojo. The reference is
the local scikit-learn 1.10.dev0 checkout (`sklearn/base.py`,
`doc/developers/develop.rst`, `sklearn/utils/validation.py`). This page covers
the shared traits in `moxie.base`, `moxie.metadata_routing`,
`moxie.utils.validation` and `moxie.warnings`, and every systematic difference
from Python. Family pages (`docs/<family>.md`) document estimator-specific
shapes, dtypes and exclusions. For checking changes see
[../README.md](../README.md) and [../notebooks/README.md](../notebooks/README.md).

## Code layout

- Public imports follow scikit-learn's module layout: `moxie.<module>`
  (`moxie.linear_model`, `moxie.svm`, ...), with reference class names,
  constructor defaults and learned `_` attribute names.
- Sources live in two places that are merged into one namespace:
  - `src/moxie/` holds `base`, `metadata_routing`, `warnings`,
    `serialization`, `utils`, `_linalg`, `_optimize`, `_special`,
    `_categorical` and the families integrated directly in the tree (for
    example `dummy`, `calibration`, `multiclass`, `linear_model`, `tree`,
    `ensemble`, `covariance`, `gaussian_process`, `mixture`, `metrics`).
  - `families/<family>/` holds the families not yet moved into `src/moxie/`: family-level code in
    `src/moxie/...`, individual algorithms in `algorithms/<name>/src/moxie/...`
    and engines reused inside the family in `shared/<engine>/src/moxie/...`.
- `DEPENDENCIES.json` lists every project: its path, module-to-file map,
  license assets and public re-exports (`__init__` contents per package).
  `notebooks/_support/assemble.py` reads it and writes the merged `moxie`
  package to `builds/deps`. Two projects providing different contents for one
  module is an error unless an `overrides` entry names the winner and a reason.
  Third-party Mojo packages come from `third_party/` submodules, precompiled
  into `builds/pkgs`.

## Shared traits (`moxie.base`)

| Capability | Trait | Contract |
| --- | --- | --- |
| Configuration, clone, fitted query | `BaseEstimator` | `Params` record; `get_params(deep=True)`, `set_params(params)`, `__sklearn_clone__()`, `__sklearn_is_fitted__()` |
| Associated types | `InputEstimator`, `TargetEstimator`, `TransformEstimator`, `SampleWeightEstimator` | Declare `Input`, `Target`, `Transformed`, `SampleWeight` once; every derived trait inherits them |
| Supervised fit | `SupervisedEstimator` | `fit(X, y)` replaces learned state |
| Unsupervised fit | `UnsupervisedEstimator` | `fit(X, y=None)`; the target is accepted for composition and ignored |
| Prediction | `Predictor` | `predict(X) -> Prediction`, rows in input order |
| Supervised score | `SupervisedScorer` | `score(X, y, sample_weight=None) -> Float64` |
| Classification | `ClassifierMixin` | Predictor + scorer; score is accuracy (subset accuracy for multilabel) |
| Ordered classes | `ClassifierClasses`, `NumericClassifierClasses` | `get_classes()` returns the fitted class order as an owned `Target`; the numeric variant adds `ClassLabelDType` |
| Regression | `RegressorMixin` | Predictor + scorer; score is R2 (uniform average for multioutput) |
| Probabilities | `ProbabilityPredictor`, `LogProbabilityPredictor` | `predict_proba`, `predict_log_proba`; columns follow class order |
| Conditional probabilities | `ProbabilityAvailability` | `has_predict_proba()` reports availability for the current configuration, before fit |
| Decision values | `DecisionFunction` | `decision_function(X) -> Decision` |
| Per-sample scores | `SampleScorer` | `score_samples(X) -> SampleScores` |
| Feature importances | `FeatureImportancesProvider` | `get_feature_importances()` returns an owned copy in input feature order; raises before fit |
| Transformation | `TransformerMixin`, `FitTransformer`, `InverseTransformer` | `transform`, `fit_transform(X, y=None)`, `inverse_transform` are independent opt-ins |
| Weighted training transform | `WeightedFitTransformer` | `fit_transform(X, *, sample_weight)` |
| Labeled output | `LabeledTransform`, `LabeledTransformer` | `transform_table`, `fit_transform_table` return a typed labeled container |
| Selectable output | `TransformOutputProvider`, `ConfigurableTransformOutput` | `transform_output`; `set_output(transform=...)` and `fit_transform_output` |
| Training labels | `FitPredictor` | `fit_predict(X, y=None) -> Labels` |
| Clustering | `ClusterIdentity`, `ClusterMixin` | Identity is independent of capabilities; `ClusterMixin` adds `fit_predict` only |
| Unsupervised score | `UnsupervisedScorer`, `WeightedUnsupervisedScorer` | `score(X, y=None)`; weighted form takes `sample_weight: Optional[ScoreWeight]` |
| Density | `DensityMixin` | `score_samples` plus `score`; aggregation is estimator-specific (KernelDensity sums, mixtures average) |
| Outliers | `OutlierMixin` | `predict` returns +1/-1; zero decision boundary; no inherited `fit_predict` |
| Weighted fit | `WeightedSupervisedEstimator`, `WeightedUnsupervisedEstimator` | Separate `fit(..., *, sample_weight)` overloads; unweighted fit stays available |
| Incremental learning | `IncrementalClassifier`, `IncrementalRegressor`, `IncrementalTransformer` | `partial_fit`; classifiers take `classes: Optional[Classes] = None` |
| Weighted updates | `WeightedIncrementalClassifier`, `WeightedIncrementalRegressor` | `partial_fit(..., *, sample_weight: PartialFitWeight)` |

Free functions: `clone[E](estimator)` calls `__sklearn_clone__`;
`is_classifier`, `is_regressor`, `is_outlier_detector` and `is_clusterer`
test trait conformance at compile time, so they hold before and after fit.
`get_tags(estimator)` returns an `EstimatorTags` snapshot from
`EstimatorTagsProvider.__sklearn_tags__()`; the record carries
`input_tags` (`one_d_array`, `two_d_array`), optional `target_tags`
(`required`, `single_output`, `multi_output`) and `_skip_test`.

Associated types can be dense or sparse arrays, `List`s, string labels or
structured records. The traits fix signatures only; each estimator documents
its accepted storage, dtypes and shapes. Generic code requires a capability
only where every conforming estimator provides it: optional behavior is a
separate trait, not a method that raises on most estimators.

## Configuration, learned state and clone

- Constructor arguments are configuration; learned state lives in separate
  fields with scikit-learn's trailing-underscore names (`coef_`, `classes_`,
  `n_features_in_`, ...). Traits cannot require fields, so each estimator
  exposes them itself.
- `Params` is an estimator-specific typed record (bound
  `Copyable & Deinitable`). `get_params` never contains fitted buffers.
- `clone` returns an unfitted estimator with independently owned
  configuration and recursively clones nested estimators.
  `FrozenEstimator` is the reference exception: its `__sklearn_clone__` keeps
  fitted state.
- A fitted copy (`.copy()`) owns its own state; it is not a clone.
- Ordinary `fit` replaces all learned state. `partial_fit` and `warm_start`
  follow each estimator's own contract.
- Inference before fit raises `NotFittedError` unless the estimator is
  stateless.

## Fitted state and validation (`moxie.utils.validation`)

`FittedState` stores `n_features_in_` and optional `feature_names_in_`.
`record_fit(n_features, feature_names=None)` replaces both (call it after
input validation); `reset()` clears them. Its checks take the estimator type
for the message and raise `NotFittedError` before fit:

| Method | scikit-learn counterpart |
| --- | --- |
| `check_fitted[E]()` | `check_is_fitted` |
| `check_n_features[E](n)` | `_check_n_features(reset=False)` |
| `check_feature_names[E](names)` | `_check_feature_names(reset=False)` |
| `check_input[E](n, names=None)` | `validate_data(reset=False)`: names, then count |
| `feature_names_in[E](input_features=None, *, generate_names=True)` | `_check_feature_names_in` |

Free functions cover estimators that store these attributes differently:
`check_is_fitted(estimator, *, msg=None)` (calls `__sklearn_is_fitted__`;
`%(name)s` in `msg` is replaced by the estimator name), `not_fitted_error[E]`,
`check_2d[E](ndim)`, `check_array_shape[E]`, `check_consistent_length(*lengths)`,
`check_n_features[E]`, `check_feature_names`, `check_feature_names_in` and
`check_feature_names_length`. `estimator_name[E]()` is
`type(estimator).__name__`: the struct name without parameters, or
`EstimatorClassName.name()` when an estimator overrides it. The optional
traits `FeatureNamesOut` (`get_feature_names_out`), `InputFeatureCount`
(`get_n_features_in`) and `EstimatorClassName` let generic compositions query
metadata.

## Fit warnings (`moxie.warnings`)

Estimators that opt in expose `fit_warnings: List[FitWarning]`. `FitWarning`
has `category` (the reference warning class name, such as
`ConvergenceWarning`) and `message`. The list starts empty; each successful
fit replaces it with that fit's warnings in order; a failed fit keeps the
previous list. Fitted copies own their list and clones start empty. Callers
read the records from the estimator (or the fitted child of a composition)
instead of Python's process-wide warning filters. Estimators that have not
opted in print warnings to stderr.

## Metadata routing (`moxie.metadata_routing`)

`MetadataRequest[key]` stores one method's request for one argument:
unset (`None`), `True`, `False` or an alias string. `SampleWeightRequest`,
`ClassesRequest` and `GroupsRequest` are the `sample_weight`, `classes` and
`groups` instances; setters take a `MetadataRequestUpdate` (default: leave
unchanged). `requested_name()` returns the key a parent should look up and
`route(metadata: Dict[String, T]) -> Optional[T]` resolves the value. An unset
request that receives its key raises `UnsetMetadataPassedError`; `False`
declines it; aliases must be ASCII identifiers and the standard name as an
alias equals `True`. The parent validates the supplied keys across all
children before fitting.

Opt-in provider traits expose owned request snapshots, available before fit:

| Trait | Request(s) and forwarding method |
| --- | --- |
| `FitMetadataRequestProvider` | `get_metadata_routing() -> SampleWeightRequest` (fit only) |
| `FitScoreMetadataRequestProvider` | `get_metadata_routing() -> FitScoreMetadataRequest` (`fit`, `score`) |
| `ScoreMetadataRequestProvider` | `get_score_request()` |
| `FitPredictWeightRequestProvider` | Weighted `fit_predict` using the fit request (KMeans, DBSCAN, ...) |
| `PartialFitMetadataRequestProvider` | `get_partial_fit_request()` |
| `PartialFitClassesRequestProvider` | `get_partial_fit_classes_request()` |
| `FitWeightRouter` | `get_fit_weight_requests()` and `fit_with_routed_weights` for meta-estimators with several weight consumers |
| `FitTransformWeightRouter`, `UnsupervisedFitWeightRouter`, `FitTransformProjectionWeightRouter` | Same, for training transforms, unsupervised fit and the labeled/selected projections |
| `FitGroupsRequestProvider`, `FitGroupsWeightRouter` | `get_fit_groups_request()`, `fit_with_groups`, and the combined groups-and-weights route |
| `FitTransformGroupsRequestProvider` | Groups for `fit_transform(..., *, groups)` (TargetEncoder, ColumnTransformer) |
| `TransformCopyRequestProvider`, `MutableTransformCopyRequestProvider` | `get_transform_request()` and `transform(X, copy=...)`; the mutable form may modify X when `copy=False` |
| `TransformOutputCopyRequest[Provider]`, `TransformTableCopyRequest[Provider]` and their `Mutable...` forms | `copy` overloads of `transform_output` and `transform_table` |
| `InverseTransformCopyRequestProvider` | `inverse_transform(X, copy=...)` |
| `PredictCopyRequestProvider` | `predict(mut X, *, copy=...)` (PLS estimators) |

Mojo dictionaries hold one value type, so a parent routes weights, classes,
groups and copy flags from separate typed dictionaries. Pipeline accepts them
as `metadata=` and `groups_metadata=`; see [pipeline.md](pipeline.md).

## Differences from Python scikit-learn

**Mutation returns a borrow.** `fit`, `set_params` and `partial_fit` mutate in
place and return `ref[self] Self`, so
`model.set_params(params).fit(X, y).predict(X)` works on concrete and generic
estimators. Discard the result explicitly when not chaining:
`_ = model.fit(X, y)`. `fit_transform` and `fit_predict` return data. A
raising call in a chain does not undo earlier calls.

**Typed parameters.** `get_params` returns the estimator's `Params` record and
`set_params(params)` takes the same type. Concrete estimators also provide
keyword overloads for partial updates, for example
`model.set_params(alpha=0.05)`. There is no heterogeneous `**kwargs`
dictionary and no `step__param` keyword routing; meta-estimators define typed
nested records (search grids may still use `"step__param"` string keys where a
family documents it).

**Optional keyword wrappers.** Parameters that accept several Python types use
a small wrapper struct with `@implicit` constructors, such as
`moxie.model_selection.SplitSize` (count or fraction) and `moxie.svm.Gamma`
(`"scale"`, `"auto"` or a value). Mojo 1.2 does not chain an implicit
conversion into an `Optional[...]` keyword, so a bare literal is rejected
there ("no matching function"): write `test_size=SplitSize(0.5)` and
`set_params(gamma=Gamma(0.01))`. Non-optional constructor arguments accept
the literal (`SVC[Int](gamma=0.001)`).

**Result records.** Functions that return several values in Python usually
return a named record: `precision_recall_fscore_support` returns
`ClassificationScores`, `roc_curve` returns `RocCurve`, solvers return
`...Result` structs. Some splitters keep Python's order as a `Tuple`
(`train_test_split` returns `(X_train, X_test, y_train, y_test)`). Family
pages give each return type.

**Typed inputs.** Dtype is a compile-time parameter. NuMojo
`NDArray[DType.float32|float64]` is the usual dense input; some estimators also
accept `List` inputs or string labels (`List[String]`, `StringTarget`).
There is no runtime dtype promotion or array-like coercion; mismatches fail
at compile time or raise.

**Errors.** Errors are Mojo `Error` values whose text is the Python exception
class, `": "`, then scikit-learn's message, for example
`"NotFittedError: This KMeans instance is not fitted yet. ..."` or
`"ValueError: X has 2 features, but KMeans is expecting 3 features as input."`.
Feature-name mismatch warnings have no native channel; those inputs are
accepted silently. `check_feature_names_in(..., generate_names=False)` returns
an empty list where scikit-learn returns `None`. `check_2d` omits the
`array=...` dump from "Expected 2D array".

**Capabilities are compile-time.** Optional methods are traits. Estimators
still enforce configuration-dependent availability at run time (SVC
`probability`, LocalOutlierFactor `novelty`, solver-specific transforms).
Weighted fit is an explicit overload with a required `sample_weight`; score
takes optional weights.

**Unsupported declarations.** Public names without an implementation exist
only where a family declares them; they raise `NotImplementedError: ...`
instead of returning placeholders.

**Not provided.** Python reflection, `repr`/HTML repr, pandas or polars output
(typed labeled containers replace it), process-wide `set_config`, automatic
metadata routing graphs, the full tag set and Python bindings.

## Implementing the traits

Mutating methods use a named mutable receiver origin and named immutable
origins for each required input:

```mojo
def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
    ref[origin] self,
    ref[x_origin] X: Self.Input,
    ref[y_origin] y: Self.Target,
) raises -> ref[self] Self:
    self._fit(X, y)
    return self
```

Apply the same form to `set_params`, unsupervised and weighted `fit`, and
every `partial_fit` overload. Keep optional inputs as ordinary `Optional`
arguments. Return `self` by reference, never a copy. The named immutable
origins avoid a Mojo conversion-thunk error ("cannot implicitly convert 'T'
value to 'ref[_] T' in synthesized conversion thunk call") when an associated
type is register-passable such as `Int`; by-value `X: Self.Input` with a
`ref[self] Self` result still fails on Mojo 1.2.0. Never use an any-origin:
inferred references on omitted optional arguments can crash the compiler.

Declare associated types once, in the ancestor traits above. On Mojo 1.2.0 a
type declared in two traits becomes two distinct types on an estimator that
conforms to both.

## Mojo 1.2.0 compiler workarounds

These are in source; re-test them on each toolchain update.

- In a parametric `comptime` alias whose value is used as a parameter,
  `List[L] == List[Float64]` evaluates to False even for `L = Float64`.
  Such aliases call the compile-time function `numeric_list_dtype` instead.
  Aliases used in `where` clauses stay aliases: the constraint solver cannot
  call functions, and the alias form is correct there.
- At `-O3`, a write inside a `for ... else:` block indexed by the outer loop
  variable is dropped. Use a flag instead of `for`/`else`.
- `FrozenEstimator[A[D, dtype]]` and `FrozenEstimator[B[D, dtype]]` overloads
  are rejected as identical signatures, so one generic frozen
  `adapt_classifier` overload serves both.
- `Variant` cannot be used with `match`; dispatch with `isa`.
- Optional keyword implicit conversion: see "Optional keyword wrappers" above.
- `std.math.exp` and `pow` are not libm-accurate; use `moxie.utils._libm`
  (see [numerics.md](numerics.md)).

## Related documents

- [shared-surface.md](shared-surface.md): utilities, random state, labels,
  categorical columns, special functions, exceptions.
- [numerics.md](numerics.md), [linalg.md](linalg.md),
  [optimize.md](optimize.md): numerical policy and shared solvers.
- [serialization.md](serialization.md): experimental native model files
  (opt-in `ModelSchema` adapters, separate from the estimator traits).
