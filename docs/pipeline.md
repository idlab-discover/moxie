# Pipelines (`moxie.pipeline`, mirrors `sklearn.pipeline`)

`Pipeline`, `FeatureUnion`, `make_pipeline` and `make_union` are implemented
in pure Mojo as statically typed compositions. Steps are move-owned by the
container and keep their own parameters and learned state; the pipeline
adds no numerical operations. Step input/output types must match exactly at
compile time (no implicit dtype conversion). `FeatureUnion` works on dense
NuMojo `NDArray[DType.float32]` or `NDArray[DType.float64]`; a `Pipeline`
carries whatever types its steps declare (arrays, `ColumnTable`, typed
categorical lists).

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `Pipeline` | partial | Two typed steps (transformer prefix + supervised predictor); longer chains nest pipelines. No `memory`, `verbose`, `transform_input`. |
| `FeatureUnion` | partial | Dense Float32/Float64 branches as a typed `UnionPair` tree; serial only (`n_jobs` `None`/`1`); no `set_output`. |
| `make_pipeline` | partial | Overloads for 2 and 3 steps only; sklearn auto-naming. |
| `make_union` | partial | Overloads for 1 to 3 branches; sklearn auto-naming. |

Native additions exported from `moxie.pipeline`:

- `TransformerPipeline` and its alias `UnsupervisedPipeline`: the
  optional-target pipeline (transformer chains, clusterers, density and
  outlier estimators as the final step).
- `Passthrough[Input, Target]`: the typed replacement for `"passthrough"`/`None` steps.
- `PipelineParams`, `FeatureUnionParams`: typed `get_params`/`set_params` records.
- `UnionStep`, `union_step`, `UnionPair`, `UnionSentinel`: FeatureUnion branch tree.
- `UnionFeatureNames`, `UnionInputFeatures`: feature-name and input-width
  capability traits (aliases of the shared `moxie.utils.validation` contracts).
- View and capability types: `PipelineSlice`, `FlatPipelineSlice`,
  `FlatPipelineSteps`, `NamedPipelineSteps`, `PipelineEstimator`,
  `PredictivePipeline`, `TransformingPipeline`.

## Usage

```mojo
from moxie.base import clone
from moxie.pipeline import Pipeline, make_pipeline, make_union
from moxie.preprocessing import StandardScaler
from moxie.decomposition import PCA
from moxie.linear_model import LinearRegression
from moxie.svm import SVC

var pipe = make_pipeline(StandardScaler(), SVC())   # names "standardscaler", "svc"
_ = pipe.fit(X, y)
var prediction = pipe.predict(X_test)
var fresh = clone(pipe)                             # configuration only

var pcr = make_pipeline(StandardScaler(), PCA(n_components=2), LinearRegression())
# Pipeline[StandardScaler, Pipeline[PCA, LinearRegression]]; inner step is named "tail"
var pca = pcr.flat_steps().named_step[PCA[]]("pca")

var union = make_union(PCA(n_components=1), StandardScaler(), PCA(n_components=2))
# branches "pca-1", "standardscaler", "pca-2"
```

Explicit construction uses two typed arguments plus names:
`Pipeline(transformer^, model^, transformer_name="prepare", estimator_name="model")`.
A transformer-only chain (`make_pipeline(SimpleImputer(strategy="median"), StandardScaler())`)
returns a `TransformerPipeline` usable as a ColumnTransformer entry.

For a classifier after a union with label-dependent branches, declare the
common target type: `make_union[target_type=List[Int]](PCA(n_components=2), SelectKBest(...))`.

## Differences from scikit-learn

- Steps are a typed two-element product, not a list of `(name, estimator)`
  tuples. Longer sequences are nested pipelines; `make_pipeline` builds the
  nesting for three steps. Replacing a step with a different type requires a
  new pipeline; same-type replacement via the public fields
  (`pipe.transformer`, `pipe.estimator`) keeps the replacement's state.
- `Pipeline` requires a supervised `Predictor` as its final step and requires
  `y` for training. Use `TransformerPipeline` / `UnsupervisedPipeline` for
  optional-target final steps (`fit(X)`, `fit_predict`, `score_samples`,
  `inverse_transform`).
- An unsupervised prefix whose target type differs from the final
  estimator's (e.g. `StandardScaler` before `SVC[...]`) is fitted with
  `y=None`. A supervised prefix must match the final target type at compile time.
- Optional methods (`predict_proba`, `predict_log_proba`, `decision_function`,
  `score`, `score_samples`, `transform`, `inverse_transform`, `classes_`) exist
  only when the final step implements the corresponding trait; otherwise use
  fails to compile. `has_predict_proba()` replaces `hasattr(pipe, "predict_proba")`.
- `classes_()`, `n_features_in_()` and `named_steps()` are methods. Step access
  is `step[index]()` (compile-time index) and `named_step[T](name)` (runtime
  name, expected type given). `slice[start, stop]()` and `flat_slice[...]()`
  return read-only borrowing views with compile-time, unit-stride bounds.
- Parameters are typed records (`PipelineParams`, `FeatureUnionParams`), not
  `step__param` dictionaries. Three-step pipelines add
  `get_flat_step_params[T](name)` / `set_flat_step_params[T](name, params)`.
  Name validation happens eagerly at construction and again at fit; child
  updates are not transactional.
- Metadata routing is explicit per call through typed dictionaries:
  `metadata=Dict[String, Weight]` for sample weights,
  `Dict[String, Bool]` (or `copy_metadata=`) for `copy` requests, and
  `groups_metadata=` for row groups. Requests are configured on the children
  with `set_fit_request` / `set_transform_request` / `set_score_request`. All
  keys are validated before any step runs. `fit(X, y, fit_params={"step__sample_weight": w})`
  is the typed form of sklearn's step-qualified fit parameters.
- `set_output` propagates to steps that support it; use `transform_output` /
  `fit_transform_output` (typed variant) or `transform_table` /
  `fit_transform_table` (native `ColumnTable`). Plain `transform` keeps its
  static return type. Steps always exchange their declared types internally.
- `transform_inplace`, `transform_table_inplace` and
  `transform_output_inplace` opt in to caller-visible mutation by a first step
  that receives a routed `copy=False`; the ordinary methods work on an
  independent workspace instead.
- FeatureUnion: validates names, weight keys and `n_jobs` eagerly; requires
  each branch to return rank-2 output with the input row count; an all-drop
  union returns shape `(n, 0)` in the union's own dtype (NumPy defaults to
  Float64). `n_features_in_()` queries the first declared branch. Verbose
  output uses a native format.

## Known gaps and numerical limits

- `memory`, `verbose` and `transform_input` are not supported on `Pipeline`
  or `make_pipeline`.
- `feature_names_in_` is not available on either composite.
- No arbitrary `**params` payloads; only the typed weight, copy and group
  routes that the children's traits support. No sklearn `MetadataRouter`
  graph, callbacks (`set_callbacks`), estimator tags or HTML display.
- Supervised `Pipeline` has no `inverse_transform` and no training-label
  `fit_predict`; those exist on `TransformerPipeline`.
- `make_pipeline` with 1 or 4+ steps and `make_union` with 0 or 4+ branches
  have no overloads; build nested/explicit compositions instead.
- FeatureUnion: no parallel execution (`n_jobs` other than `None`/`1` raises),
  no sparse stacking, no mixed-dtype promotion, no name-based branch lookup
  (`named_transformers`, `union[name]`); access branches through the typed
  tree (`union.transformer_list.first.estimator`). Feature-name fallback to
  DataFrame branch outputs is unavailable.
- No native persistence schema for pipelines or unions.
- Grid search over pipelines needs a typed `DenseSupervisedAdapter` with a
  parameter callback; dynamic string grids are not interpreted automatically.

## Internal structure

`src/moxie/pipeline.mojo` is the facade. Sequential engines live in
`src/moxie/_pipeline_sequential.mojo`, step/slice views in
`_pipeline_contracts.mojo`, FeatureUnion in `_pipeline_union.mojo`, factories
in `_pipeline_api.mojo`, and name/mode validation in `_pipeline.mojo`.

## Notebooks

- [plot_classifier_comparison.ipynb](../notebooks/pipeline/plot_classifier_comparison.ipynb)
- [plot_feature_union.ipynb](../notebooks/pipeline/plot_feature_union.ipynb)
