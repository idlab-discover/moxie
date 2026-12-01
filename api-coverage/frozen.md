# Frozen API coverage

Reviewed from Moxie main `d66f6252` through the local Frozen changes below
and against the clean local scikit-learn
`1.10.dev0` checkout at `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
The oracle paths are `sklearn/frozen/__init__.py`, `sklearn/frozen/_frozen.py`,
`sklearn/frozen/tests/test_frozen.py`, and `examples/frozen/plot_frozen_examples.py`
in that checkout. sklearn's only public export is `FrozenEstimator`. Its dynamic
delegation exposes the child's other methods and attributes, so the table lists
the wrapper API and the typed capabilities Moxie exposes for that delegation.
The [family API](../docs/frozen/api.md) gives native call signatures and the
[interface contract](../docs/interfaces.md) defines the shared traits.

In the table, source references to **wrapper** mean
[`src/moxie/frozen/_frozen.mojo`](../src/moxie/frozen/_frozen.mojo). Test and
comparison filenames are relative to [`tests/frozen/`](../tests/frozen/), unless
a different path is given. A fixture verifies the listed case only. A passing
wrapper dispatch case does not measure parity of all possible children.

## Public API and delegated capabilities

| API | Status and current semantics | Source and evidence |
| --- | --- | --- |
| `FrozenEstimator(estimator)`, `estimator`, `__getattr__` | Adapted. Construction consumes an estimator into shared storage. `estimator()` provides an immutable borrow for learned attributes and custom read-only methods. Arbitrary attribute names and child-specific method overloads require an explicit typed wrapper capability or access via the child. | Wrapper `__init__`, `estimator`. `test_frozen.mojo`, `test_family.mojo`, `negative/frozen_mutation.mojo`. |
| `fit`, fitted-state hooks | Adapted. No-op after a fitted-state check, returns a mutable borrow of the outer wrapper. Supervised, optional-target and weighted fit have typed entry points. The generic two-argument overload also ignores unrelated types. Arbitrary extra fit arguments have no dynamic forwarding mechanism in Mojo. | Wrapper `fit`, `__sklearn_is_fitted__`. `test_frozen.mojo`, `test_family.mojo`, `test_frozen_metadata.mojo`, `compare_reference.py`. |
| `fit_transform`, `fit_predict` | Deliberately unavailable, as in sklearn. Mojo rejects both at compile time. | Wrapper trait list. `negative/frozen_fit_transform.mojo`, `negative/frozen_fit_predict.mojo`. |
| `clone` / `__sklearn_clone__` | Adapted. Wrapper values share the fitted allocation, including after the original wrapper leaves scope. Python returns the same wrapper object. | Wrapper `__sklearn_clone__`. `test_frozen.mojo`, `compare_reference.py`, `compare_frozen_updates.py`. |
| `get_params(deep=True)`, `FrozenParams[E]` | Adapted. Depth is ignored and the typed record holds only the estimator handle. Restore from the record or inspect it through its immutable accessor. | Wrapper `FrozenParams`, `get_params`, record constructor. `test_frozen.mojo`, `compare_reference.py`, `negative/frozen_param_mutation.mojo`. |
| `set_params` | Adapted. Same concrete estimator type only, replacement affects the receiving wrapper's handle, and no arguments is a no-op. Returns a mutable borrow, while the pinned implementation returns `None`. Nested updates and mutating via an accessor fail at compile time. | Wrapper `set_params`. `test_frozen.mojo`, `compare_reference.py`, `negative/frozen_{nested_params,inner_params,mutation}.mojo`. |
| `predict` | Conditional on `Predictor`. Preserves the child's type and errors. The typed direct copy overload and routed pipeline overload accept only supported copy arguments. | Wrapper `predict`, `get_predict_request`. `test_frozen_capabilities.mojo`, `compare_reference.py`, `compare_metadata_routing.py`. |
| `predict_proba`, `has_predict_proba` | Conditional probability and optional availability traits. Configuration-dependent restrictions are inherited. | Wrapper `predict_proba`, `has_predict_proba`. `test_frozen_capabilities.mojo`, `compare_reference.py`, `negative/frozen_proba.mojo`. `test_frozen_updates.mojo` and `compare_frozen_updates.py` check SVC availability before fit, through nesting and after replacement. |
| `predict_log_proba`, `decision_function` | Independently conditional traits. A wrapped compatible pipeline also accepts Boolean copy metadata for these methods and `predict_proba`. | Wrapper response methods. `test_frozen_capabilities.mojo`, `test_frozen_composition.mojo`, `compare_metadata_routing.py`. |
| `score` | Conditional supervised, density and optional-target scoring. For supported traits it also forwards weights, score requests and wrapped-pipeline copy metadata. | Wrapper `score`, `get_score_request`. `test_frozen_capabilities.mojo`, `compare_reference.py`, `compare_metadata_routing.py`. Combined pipeline copy and weight parity in `tests/pipeline/nested_copy_inference_parity.py` and `tests/pipeline/cluster_score_parity.py`. |
| `score_samples` | Conditional on `SampleScorer`, preserving the result type. Density and outlier results follow the child. | Wrapper `score_samples`. `test_frozen_capabilities.mojo`, `compare_reference.py`. |
| `transform`, `inverse_transform` | Independently conditional. Supported child copy flags and wrapped-pipeline copy aliases use typed overloads. Ordinary wrapped-pipeline forward calls preserve caller input, with explicit `transform_inplace` for mutable first steps. Inverse routing visits steps in reverse. | Wrapper transform and inverse methods. `test_frozen_capabilities.mojo`, `test_frozen_composition.mojo`, `compare_reference.py`, `compare_metadata_routing.py`, `negative/frozen_transform.mojo`. |
| `transform_table`, `transform_output`, `set_output` | Adapted. Two native inference methods preserve the child's labeled or selected output and supported copy behavior. Configure output before wrapping. Dynamic `set_output` on a frozen child and Python pandas/Polars return objects are outside the immutable typed interface. | Wrapper table, output and mutable routing methods. `test_frozen_metadata.mojo`, `compare_metadata_routing.py`, `tests/pipeline/test_transforming_pipeline.mojo`. |
| `partial_fit` | Adapted. Unweighted classifier, regressor and transformer signatures, plus weighted classifier and regressor updates, mutate the shared child. This follows sklearn delegation and can initialize an unfitted child. The weights and optional classes use the child’s associated types. | Wrapper `partial_fit`. `test_frozen_updates.mojo`, `compare_frozen_updates.py`, `compare_metadata_routing.py`, `negative/frozen_partial_fit.mojo`. |
| `classes_`, `get_classes` | Adapted. Direct attributes use the child borrow. Shared ordered classes and numeric label-selection traits are forwarded when declared. | Wrapper `get_classes`. `test_fixed_threshold.mojo`, `compare_fixed_threshold.py`, `tests/pipeline/test_pipeline_classes.mojo`. |
| `get_feature_names_out`, `n_features_in_` | Adapted. Conditional `FeatureNamesOut` and `InputFeatureCount`; native width accessor is `get_n_features_in()`. Width support depends on the child's trait and fitted-state semantics. | Wrapper metadata methods. `test_frozen_composition.mojo`, `compare_composition_width.py`. |
| `feature_importances_` and other fitted attributes | Adapted. Borrowing the child provides read-only attributes. `get_feature_importances()` preserves the optional shared provider, including owned results and unfitted errors. | Wrapper `estimator()`, `get_feature_importances()`; shared `src/moxie/base.mojo`. `test_frozen_updates.mojo` and `compare_frozen_updates.py` test a decision tree before and after fit. |
| Classifier, regressor, outlier and cluster identity, `moxie.frozen.is_clusterer` | Adapted. Shared traits convey identity independently of fit. `is_clusterer` is the shared helper re-exported by Frozen. `ClusterIdentity` does not require the prohibited `fit_predict`. | Wrapper trait declarations, `src/moxie/base.mojo`, `DEPENDENCIES.json`. `test_frozen_capabilities.mojo`, `compare_frozen_updates.py`. |
| `__sklearn_tags__` and pairwise capability | Partial. Native tags are optional and return an owned snapshot with wrapper-only `_skip_test=True`. The shared record represents a subset of sklearn tags. The separate `PairwiseInput` trait preserves a child’s configuration-dependent pairwise flag before fit, through clones and after replacement. A fuller tag record would require shared framework fields and tests. | Wrapper `__sklearn_tags__`; `test_frozen_updates.mojo`, `compare_frozen_updates.py`. Shared pairwise contract in `src/moxie/_multiclass_contracts.mojo`. |
| `__getitem__`, `len`, `named_steps` on a pipeline | Partial. A two-step pipeline offers typed positional and runtime-name lookup, a read-only mapping view and a count of the two stored steps. A longer right-nested pipeline presents its immediate tail as a single step, while sklearn exposes a flat sequence. Inspect the child via `estimator().flat_steps()` for the pipeline owner's supported flat view. A frozen flat lookup needs a typed view and tests that preserve child ownership. | Wrapper `PipelineSteps` witnesses, `src/moxie/_pipeline_contracts.mojo`, `src/moxie/_pipeline_sequential.mojo`. `test_frozen_composition.mojo`, `compare_composition_width.py`, `negative/frozen_{step_bounds,step_mutation,named_step_mutation}.mojo`. The frozen case is scoped to immediate steps. |
| Pipeline slicing, `FrozenPipelineSlice` | Partial. Compile-time clipped half-open bounds and unit stride, owned shared lifetime, immutable step access, and selected transform/predict/probability methods. This covers the two immediate steps. Both implementations reject a nonunit stride, with a compile-time error in Mojo. Flat slicing across a longer pipeline needs an owning typed view. Additional read-only methods on a nonempty slice are accessed via `slice.estimator()`. The type is returned by `slice` but its direct public import is missing from assembled exports despite the source initializer. Add `"FrozenPipelineSlice": "moxie.frozen._frozen"` under the `moxie.frozen` exports and compile a public import test. | Wrapper `slice`, `FrozenPipelineSlice`, `src/moxie/frozen/__init__.mojo`, `DEPENDENCIES.json`. `test_frozen_composition.mojo`, `compare_composition_width.py`, `negative/frozen_{slice_stride,slice_mutation}.mojo`. |
| ColumnTransformer indexing | Adapted. `named_transformers_[T](name)` returns a typed copy under the Compose contract, including fitted remainder or stored empty-selection child when present. Symbolic entries are inspected via the child's records. There is no dynamic heterogeneous indexing or mutable child borrow. | Wrapper `named_transformers_`, `src/moxie/compose/_column_transformer.mojo`. `test_frozen_composition.mojo`, `compare_composition_width.py`. |
| `get_metadata_routing`, per-method requests and setters | Partial. Fit/score and incremental snapshots cover supported weight/class requests. Transform, inverse and prediction copy requests use typed getters, aliases and execution overloads. Wrapped pipelines also route supported Boolean inference metadata. The child is configured before wrapping. Arbitrary payloads, post-freeze setters and a generic Python routing graph are unavailable because native dictionaries and traits encode specific payloads and endpoint signatures. Add any further typed requests alongside the relevant composition owner's contract. | Wrapper metadata providers and routing methods. `test_frozen_metadata.mojo`, `compare_metadata_routing.py`, `tests/pipeline/test_pipeline_nested_copy_inference.mojo`, `tests/pipeline/test_pipeline_cluster_score.mojo`. |
| Serialization | Unsupported for a standalone frozen wrapper. Reconstruction requires a typed child schema and a decision about preserving shared handles across encoded objects. Family-owned calibrated model schemas support specific frozen children. Use those schemas where applicable or design an opt-in wrapper schema with alias and fitted-state tests. | `docs/serialization.md`, `docs/calibration/family.md`, `tests/calibration/test_list_serialization.mojo`. No standalone wrapper schema at baseline. |
| `FrozenEstimatorAPI` | Native family contract extending `BaseEstimator`, also used by calibration to recognize a frozen child. | `src/moxie/frozen/_base.mojo`, `src/moxie/_calibration_estimator.mojo`, `test_family.mojo`. |

For supported copy aliases, a wrapped pipeline can route through a frozen
child inside another pipeline. Pinned sklearn accepts these aliases on the
direct frozen call and rejects the inner aliases at the parent. The routing
comparison checks that rejection and uses equivalent stage-by-stage sklearn
calls for the native nested result. Ordinary typed calls preserve caller
buffers. Explicit mutable overloads expose supported in-place behavior.

## Tracker #4 disposition

| Part | Disposition and current evidence | Remaining work |
| --- | --- | --- |
| 1. Calibrate a frozen classifier | The hand-written adapter blocker is closed for supported classifiers. `adapt_classifier(FrozenEstimator(model^))` comes from `src/moxie/_calibration_adapter.mojo`; `src/moxie/_calibration_estimator.mojo` detects the frozen contract. Typed convenience constructors are described in `docs/calibration/family.md`. `tests/calibration/test_discriminant_adapter.mojo` and `check_discriminant_adapter.py` cover LDA/QDA, `test_logistic_adapter.mojo` and `check_logistic_adapter.py` cover LogisticRegression, and the calibration parity runner covers GaussianNB. The frozen gallery uses the public adapter. | Constructor spelling and generic response/label constraints still differ from Python. The calibration owner can extend supported classifier contracts where a concrete caller requires a new label or response form. |
| 2. `FixedThresholdClassifier` (model selection #3 part 5) | The scaffold blocker is closed. `families/model_selection/src/moxie/model_selection/_classification_threshold.mojo` owns the implementation; `test_fixed_threshold.mojo` and `compare_fixed_threshold.py` cover a frozen production classifier, threshold behavior, clone/refit and unchanged response methods. The gallery uses the public constructor. | See the model-selection [fixed-threshold contract](../families/model_selection/docs/fixed-threshold.md) for supported responder and label types. |
| 3. `LogisticRegression` and gallery (linear model #8 part 1) | The missing-estimator blocker and LDA substitution are closed. Native `src/moxie/linear_model/_logistic.mojo` and the [gallery notebook](../notebooks/frozen/plot_frozen_examples.ipynb) use LogisticRegression and the official fixture. The notebook still computes Brier loss in Python and labels it a gap. Current `src/moxie/metrics/_brier.mojo` exports a native dense implementation. | Update the gallery to compare the native Brier result and rerun it in its existing notebook environment. Stored notebook outputs are historical. |
| 4. Pipeline and FeatureUnion width | Closed for the reported types. `src/moxie/_pipeline_sequential.mojo` and `src/moxie/_pipeline_union.mojo` implement `InputFeatureCount`; Frozen forwards it. `test_frozen_composition.mojo` and `compare_composition_width.py` cover widths, unfitted state and cloned/nested lookup cases. | A child without the width trait still lacks the native query. Its owner must expose the trait to opt in. |
| 5. Tags, indexing and routing | Partially implemented. Native tags, shared cluster identity, typed pipeline step and slice access, typed column lookup, and per-method routing are present. The three family tests are `test_frozen_updates.mojo`, `test_frozen_composition.mojo`, and `test_frozen_metadata.mojo`, with pinned comparisons above. Current main contains the whole-pipeline routing work through `82cb2a65`. | The tag subset, immediate-step access, immutable lookup, and typed routing boundaries are listed above. Design longer-step access with the pipeline owner and align the assembled slice export. Use the existing typed routing contract when adding a new payload or method. |
| 6. CV/search and the struct-level constraint (model selection #3 parts 1 and 3) | The reported dense classifier and classifier-pipeline blocker is closed. `BaseEstimator.Params` in `src/moxie/base.mojo` carries the needed bounds. `DenseSupervisedAdapter` in the model-selection search owner supports those combinations without a handwritten adapter or scorer. `test_frozen_composition.mojo` runs cross-validation, grid search and randomized search for both. `compare_cv_search.py` checks the pinned sklearn search failure from `set_params` returning `None`, then compares the native results to equivalent pinned CV and inference calls. | Nonempty spaces need a typed parameter applier and pairwise data needs a suitable CV adapter. The shipped dense adapter slices rows for ordinary supervised inputs, so its successful dense tests establish no precomputed-kernel CV parity. |

## Validation and PR disposition

- Current-source inspection used the original six-part tracker, the October
  reference map and the November delivery reports as pointers. The older
  claims about a threshold scaffold, absent LogisticRegression, mandatory
  handwritten calibration adapters and missing pipeline widths predate the
  current implementation.
- Checkout `../moxie-ticket-04` was inspected read-only. Git reported a clean,
  detached tree at `82cb2a65`, already an ancestor of the audited main. Its
  final score-routing work is present in `_frozen.mojo` and the pipeline
  score consumers above. There was no unique working-tree patch to salvage.
- The supplied open implementation PR list was empty. There are no PR diffs
  or individual closure dispositions to reconcile. The six tracker parts
  above record the disposition of the original tracking PR #4.
- The scoped rerun uses the supplied locked environment and a private assembly
  of current sources. The assembler requires a checkout-local copy of the
  locked `mojo_snappy.mojoc` artifact. The existing pinned sklearn support
  build is read-only. The Python comparisons verify the local revision and
  load pinned source or compare installed Python files against the pin.
- The saved gallery output and the November calibration and pipeline consumer
  runs are historical. Gallery execution and calibration parity for LDA, QDA
  and GaussianNB remain outside this audit's selected consumer reruns.

| Current scoped check | Result |
| --- | --- |
| `python tools/frozen_checks.py all` | Fresh assembly at Mojo 1.0.0, seven native contract binaries, the example and all 14 expected compile failures passed. Parity ran the six comparison scripts listed below. The probability and transform negatives now match the missing trait diagnostics emitted by the locked compiler for the overloaded methods. |
| `python tests/frozen/compare_reference.py` | 51 comparisons passed against the pin. Predictions and synthetic dispatch observations compare exactly; Float64 R2 allows `rtol=atol=1e-12` for reduction order. |
| `python tests/frozen/compare_frozen_updates.py --sklearn-root ../scikit-learn` | 24 exact comparisons. The new cases include weighted regressor updates, SVC pairwise input and probability availability, and decision-tree feature importances. Native checks also cover the rejected update, clone and parameter-handle visibility, an unfitted tree, and the independence of the returned importances. |
| `python tests/frozen/compare_metadata_routing.py --sklearn-root ../scikit-learn` | 26 exact routing comparisons and 44 copy observations. The copy cases use the documented tolerance for PLS matrix arithmetic. |
| `python tests/frozen/compare_composition_width.py` | Exact pipeline and union widths, indexed transform values and predictions, and column lookup. Slice transform and probability tolerances are `1e-14` and `1e-12` for Float64 arithmetic, respectively. |
| `python tests/frozen/compare_cv_search.py` | 20 score comparisons and two exact refit prediction arrays. Search means allow `atol=1e-15` for averaging order. |
| `python tests/frozen/compare_fixed_threshold.py` | 52 exact comparisons passed against the pin. |
| Build `tests/pipeline/test_pipeline_cluster_score.mojo` and run `python tests/pipeline/cluster_score_parity.py builds/tests/pipeline/test_pipeline_cluster_score` | Exact scores for frozen KMeans and the peer clusterers in both dtypes. The nested unweighted density score also matched exactly. |
| Build `tests/pipeline/test_pipeline_nested_copy_inference.mojo` and run `python tests/pipeline/nested_copy_inference_parity.py` | Exact labels and scores in Float32 and Float64. The largest array differences were `2.03e-6` and `1.78e-15`, respectively, within the comparison bounds for transform and response arithmetic. |
| Build `tests/calibration/test_logistic_adapter.mojo` and run `python tests/calibration/check_logistic_adapter.py builds/tests/calibration/test_logistic_adapter` | Exact classes, predictions and accuracy in four cases, including two frozen LogisticRegression cases. The frozen probability errors were within the comparison's dtype-specific bounds. |
| Direct import probe against `builds/deps` | `from moxie.frozen import FrozenPipelineSlice` fails because the generated package lacks that export. |

The owner consumer builds use the same private assembly, with
`-O1 --fp-mode=contract=off -I builds/deps`. The Pipeline tests also use
`-I tests/pipeline -I tests/compose/support`. Set `MODULAR_HOME` to the locked
environment's `share/max` and `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1`.
Use an existing sklearn source-build package for the pin on `PYTHONPATH`.
The locked environment's stock sklearn 1.9.1 lacks a private helper required
by the pinned metadata reference.
