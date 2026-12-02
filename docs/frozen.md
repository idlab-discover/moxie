# Frozen estimators (`moxie.frozen`, mirrors `sklearn.frozen`)

`moxie.frozen.FrozenEstimator[E]` wraps any `BaseEstimator & Deinitable` so
that `fit` becomes a fitted-state check and the wrapped model is never
retrained. Inference capabilities of the child are forwarded conditionally
through Mojo traits, preserving the child's associated input, output types,
shapes and dtypes; the wrapper performs no conversions or numerical work. The
package also exports `FrozenParams`, the family trait `FrozenEstimatorAPI`
(used by calibration to recognize a frozen child) and `is_clusterer`
(re-exported from `moxie.base`).

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `FrozenEstimator` | implemented (adapted) | Typed forwarding of the child's inference, scoring, metadata-request and inspection capabilities; see below. |

Wrapper behavior relative to scikit-learn:

| sklearn member | Status | Notes |
| --- | --- | --- |
| `FrozenEstimator(estimator)`, `estimator` | adapted | Construction consumes the child (`model^`). `estimator()` returns an immutable borrow for learned attributes and custom read-only methods. |
| `fit` | adapted | Checks fitted state only, ignores data; supervised, unsupervised, weighted and generic two-argument overloads. Returns a mutable borrow. |
| `fit_predict`, `fit_transform` | unavailable (as in sklearn) | Rejected at compile time. |
| `__sklearn_clone__` / `clone` | adapted | Returns a wrapper value sharing the same fitted allocation. |
| `get_params`, `set_params` | adapted | `FrozenParams[E]` holds only the estimator handle; `deep` is ignored. Replacement must be the same concrete type. Nested (`estimator__x`) updates fail at compile time. |
| `predict`, `predict_proba`, `predict_log_proba`, `decision_function`, `score_samples` | implemented | Each conditional on the child's trait; `has_predict_proba()` follows configuration-dependent availability (e.g. SVC `probability`). |
| `score` | implemented | Supervised, unsupervised and density scoring with optional sample weights. |
| `transform`, `inverse_transform` | implemented | Conditional; copy-flag overloads where the child supports them. |
| `transform_table`, `transform_output` | adapted | Forward the child's labeled or selected output. `set_output` on a frozen child is not available; configure output before wrapping. |
| `partial_fit` | implemented | Forwarded for incremental classifiers, regressors and transformers (weighted variants included); mutates the shared child, as in sklearn. |
| `classes_`, `n_features_in_`, `feature_importances_`, `get_feature_names_out` | adapted | `get_classes()`, `get_n_features_in()`, `get_feature_importances()`, `get_feature_names_out()`; other attributes via `estimator()`. |
| `__sklearn_tags__` | partial | `get_tags(frozen)` returns the child's native tag subset with `_skip_test=True`; pairwise input through `moxie.multiclass.pairwise_input(frozen)`. |
| `get_metadata_routing` and request getters | partial | Typed snapshots for fit/score sample weights, partial-fit weights/classes, and transform/inverse-transform/predict `copy` requests. |
| Pipeline `__getitem__`, `len`, `named_steps` | partial | `step[i]()`, `named_step[T](name)`, `named_steps()`, `len` cover the two immediate steps of a wrapped `Pipeline`/`TransformerPipeline`. |
| Pipeline slicing | partial | `slice[start, stop]()` returns a read-only `FrozenPipelineSlice` with unit stride. |
| ColumnTransformer `named_transformers_` | adapted | `named_transformers_[T](name)` returns a typed copy. |
| Serialization | not implemented | No standalone wrapper schema. |

## Usage

```mojo
from moxie.frozen import FrozenEstimator
from moxie.base import clone

_ = model.fit(X, y)
var frozen = FrozenEstimator(model^)
_ = frozen.fit(X, different_y)   # checks fitted state, never calls model.fit
var same_state = clone(frozen)   # shares the fitted model
var predictions = same_state.predict(X)
```

With a fixed decision threshold (see [model selection](model_selection.md)):

```mojo
from moxie.frozen import FrozenEstimator
from moxie.linear_model import LogisticRegression
from moxie.model_selection import FixedThresholdClassifier

var classifier = LogisticRegression()
_ = classifier.fit(X_train, y_train)
var model = FixedThresholdClassifier(FrozenEstimator(classifier^), threshold=0.9)
var labels = model.predict(X_test)
```

## Differences from scikit-learn

- **Shared ownership instead of object identity.** The wrapper holds the child
  in a reference-counted allocation. Copies, `clone(frozen)` and
  `get_params()` records share it and stay valid after the original wrapper is
  gone. Python's clone returns the same object; here it returns a new wrapper
  value on the same child. `set_params(estimator=new_model^)` replaces the
  child in that wrapper only; earlier clones and parameter records keep the
  old child. Pass `model.copy()` at construction to keep an independent source.
- **Immutable access.** `estimator()` and parameter records give immutable
  borrows; calling mutating methods through them fails to compile (stricter
  than Python's mutable `frozen.estimator`). `partial_fit` is the one path
  that mutates the shared child, and the change is visible through every
  wrapper sharing it. Shared handles do not synchronize concurrent use.
- **Capabilities are traits.** A method exists only when the child implements
  the matching trait (`Predictor`, `ProbabilityPredictor`,
  `LogProbabilityPredictor`, `DecisionFunction`, `TransformerMixin`,
  `InverseTransformer`, `SampleScorer`, `SupervisedScorer`,
  `UnsupervisedScorer`, `DensityMixin`, `FeatureNamesOut`,
  `InputFeatureCount`, `FeatureImportancesProvider`, `ClassifierClasses`,
  `EstimatorTagsProvider`, the incremental traits and the metadata request
  providers). Classifier, regressor, outlier and cluster identity are
  preserved as traits; `is_clusterer(frozen)` uses `ClusterIdentity`, which
  does not require `fit_predict`. Arbitrary attribute forwarding
  (`__getattr__`) and child-specific overloads outside these traits are not
  synthesized.
- **Fluent returns.** `fit`, `partial_fit` and `set_params` return a mutable
  borrow of the wrapper (sklearn's `set_params` returns `None` here, which
  also breaks sklearn's own searches over frozen estimators; Moxie's searches
  work, see below). `set_params()` with no arguments is a no-op.
- **Metadata requests** are set on the child before freezing. The wrapper
  exposes typed request snapshots (`get_metadata_routing()`,
  `get_score_request()`, `get_partial_fit_request()`,
  `get_partial_fit_classes_request()`, `get_transform_request()`,
  `get_inverse_transform_request()`, `get_predict_request()`). Resolve an
  alias with `request.route(metadata)` and pass the result by keyword, e.g.
  `frozen.predict(X, copy=frozen.get_predict_request().route(metadata))`.
  Weighted `fit` checks fitted state and ignores the weight; `score` forwards
  it.
- **Copy flags and in-place work.** `transform(X, copy=...)` and
  `predict(X, copy=...)` overloads exist only for children with copy
  requests; children that work in place (PLS) take mutable `X` there. A wrapped
  pipeline accepts the steps' copy aliases as `metadata=` on `transform`,
  `transform_table`, `transform_output`, `predict`, `predict_proba`,
  `predict_log_proba`, `decision_function`, `inverse_transform` and `score`
  (`copy_metadata=` for scoring), borrowing and preserving `X`; the
  `*_inplace` transform variants take mutable `X`. Parent pipelines validate
  aliases from inside a frozen child pipeline, which the pinned sklearn parent
  rejects.
- **Pipeline access** is typed: `frozen.step[0]()` / `step[-1]()` resolve at
  compile time, `named_step[StandardScaler[]]("standardscaler")` checks the
  type at run time (`KeyError` for a missing name, `TypeError` for a type
  mismatch). `frozen.slice[stop=1]()` uses Python bounds rules; strides other
  than 1 fail to compile. Slices are read-only and expose `transform`,
  `predict` and `predict_proba` when the selected step supports them; use
  `slice.estimator()` for other methods.
- **Dense CV and search** work with a frozen classifier or classifier pipeline
  through `DenseSupervisedAdapter`; each fold scores the original fitted model
  via a frozen clone. An empty grid evaluates that configuration once;
  nonempty spaces need a typed parameter applier and same-type replacement.

## Known gaps and numerical limits

- Pipeline step access covers only the two immediate steps of a right-nested
  pipeline; a longer pipeline presents its tail as one step. Use
  `frozen.estimator().flat_steps()` for the pipeline's flat view.
- `FrozenPipelineSlice` is exported from the package initializer but is
  missing from the generated public export list, so
  `from moxie.frozen import FrozenPipelineSlice` fails in assembled builds. It
  is still returned by `slice`.
- Tags are the shared native subset, not the full sklearn tag record.
- Arbitrary fit `*args`/`**kwargs`, post-freeze request setters, dynamic
  `set_output`, pandas/Polars outputs and a general routing graph are not
  available.
- No serialization of a standalone wrapper. Calibration model schemas
  support specific frozen children (see [serialization](serialization.md) and
  [calibration](calibration.md)).
- Errors from the child (including configuration-dependent ones such as
  probability on an SVC without `probability=True`) propagate unchanged.

## Internal structure

`src/moxie/frozen/_frozen.mojo` holds `FrozenEstimator`, `FrozenParams` and
`FrozenPipelineSlice`; `src/moxie/frozen/_base.mojo` declares
`FrozenEstimatorAPI`. Pipeline step traits come from
`src/moxie/_pipeline_contracts.mojo` (see [pipeline](pipeline.md)); shared
estimator traits are described in [interfaces](interfaces.md).

## Notebooks

- [plot_frozen_examples.ipynb](../notebooks/frozen/plot_frozen_examples.ipynb)
