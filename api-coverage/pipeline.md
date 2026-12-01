# Pipeline API coverage

Source audit starts at Moxie `b7db9615`. The oracle is the clean local
scikit-learn 1.10.dev0 checkout at `4358542a1bd39af2e7e1cbace8b9fed067473c5b`,
specifically `sklearn/pipeline.py`, `sklearn/tests/test_pipeline.py`,
`sklearn/callback/_callback_support.py` and `doc/modules/compose.rst`.
The four sklearn exports are available through [moxie.pipeline](../src/moxie/pipeline.mojo).
Coverage describes the native signatures and storage types exercised by the
cited contracts. It does not imply parity for arbitrary child estimators.

## Pipeline

Source paths in the tables are relative to the repository root. Tests listed
as evidence are tracked tests. See [reruns](#validation) for current results.

| Reference API | Coverage and Mojo behavior | Implementation and evidence |
| --- | --- | --- |
| `Pipeline(steps, ...)`, `steps` | Adapted. Two move-owned typed stages and names per node. A longer sequence nests nodes, and types fix which replacements are legal. `Pipeline` requires a supervised predictor at the end. Use `TransformerPipeline` or its alias `UnsupervisedPipeline` for an optional-target terminal. A supervised transformer without `Predictor` needs a distinct terminal contract. | `src/moxie/_pipeline_sequential.mojo` (`Pipeline`, `TransformerPipeline`), `tests/pipeline/{test_sequential,test_transforming_pipeline,test_unsupervised_pipeline}.mojo`. |
| `steps` sentinels | Adapted. `Passthrough[Input, Target]()` models `None` and `"passthrough"`. Returned identity data is owned. An all-passthrough chain needs explicit names for `get_feature_names_out`. | `_pipeline_sequential.mojo` (`Passthrough`), `tests/pipeline/{test_pipeline_passthrough.mojo,passthrough_parity.py}`. |
| `memory=None` | Unsupported beyond fitting the stored instances in place. There is no native transformation cache, cache key or clone-on-cache contract. Define those together before adding the option. | `_pipeline_sequential.mojo` constructors and fit paths, [native boundary](../docs/pipeline/sequential.md#current-boundary). |
| `verbose=False` | Unsupported. Sequential fit has no step logging option. Add and test an opt-in per-step reporting contract. | `_pipeline_sequential.mojo` constructors, [native boundary](../docs/pipeline/sequential.md#current-boundary). |
| `transform_input=("X_val",)` | Unsupported. Typed metadata forwarding passes weights, groups and copy flags to children. There is no typed route to transform validation data through preceding steps. Define its value type, prefix projection and row alignment first. | `_pipeline_sequential.mojo` routing overloads, [metadata contracts](../docs/interfaces.md#sample-weight-requests). |
| `fit(X, y=None, **params)` | Partial. Fluent supervised fit requires `y`. Optional-target fit accepts `None`. Compatible targets are forwarded, and an unsupervised prefix with a different target type receives `None`. Direct terminal weights and typed request routes cover documented weight, group and copy combinations. There is no arbitrary `step__param` dictionary or arbitrary metadata payload. | `_pipeline_sequential.mojo` (`fit`, `_fit_transform`, request helpers), `tests/pipeline/{test_pipeline_prefix_target,test_pipeline_fit_metadata,test_pipeline_weighted_fit,test_calibrated_pipeline}.mojo`, `tests/pipeline/{parity,fit_metadata_parity,weighted_fit_parity,calibrated_pipeline_parity}.py`. |
| `predict(X, **params)` | Partial. Transforms the prefix and forwards typed predictions. Typed copy routes cover eligible prefix and terminal providers. Other prediction metadata needs a corresponding native provider and forwarding overload. | `_pipeline_sequential.mojo` (`predict`), `tests/pipeline/{test_pipeline_optional_predict,test_pipeline_nested_copy_inference,test_heterogeneous_compositions}.mojo`, `tests/pipeline/{optional_predict_parity,nested_copy_inference_parity,heterogeneous_compositions_parity}.py`. |
| `fit_predict(X, y=None, **params)` | Partial. The optional-target pipeline forwards training labels from an eligible final estimator, with typed fit-weight and prefix copy routes. The supervised pipeline has no training-label trait or forwarding overload, and arbitrary metadata is outside the typed routes. | `_pipeline_sequential.mojo` (`TransformerPipeline.fit_predict`), `tests/pipeline/{test_pipeline_cluster,test_pipeline_outliers}.mojo`, `tests/pipeline/{unsupervised_parity,outlier_parity}.py`. |
| `predict_proba(X, **params)` | Partial. Forwards child probabilities and exposes the child's configuration-dependent availability when supported. Typed copy flags cover intermediate projections. General terminal probability metadata needs a method-specific provider. | `_pipeline_sequential.mojo` (`has_predict_proba`, `predict_proba`), `tests/pipeline/{test_pipeline_probability,test_pipeline_mixture_probability,test_pipeline_slice_responses}.mojo`, `tests/pipeline/{parity,mixture_probability_parity}.py`. |
| `predict_log_proba(X, **params)` | Partial. Forwards the child's own result and supports eligible prefix copy requests. No general terminal log-probability metadata provider exists. | `_pipeline_sequential.mojo` (`predict_log_proba`), `tests/pipeline/test_pipeline_probability.mojo`, `tests/pipeline/{parity,optional_log_probability_parity}.py`. |
| `decision_function(X, **params)` | Partial. Forwards the child's typed result. Eligible prefix copy flags can be routed. Other terminal metadata has no native decision request provider. | `_pipeline_sequential.mojo` (`decision_function`), `tests/pipeline/test_pipeline_decision.mojo`, `tests/pipeline/{parity,slice_responses_parity}.py`. |
| `score_samples(X)` | Implemented when the terminal supplies the sample scoring trait. Return type, row order and values are kept. | `_pipeline_sequential.mojo` (`score_samples`), `tests/pipeline/{test_pipeline_samples,test_pipeline_density}.mojo`, `tests/pipeline/{parity,unsupervised_parity}.py`. |
| `score(X, y=None, sample_weight=None, **params)` | Partial. Supervised and optional-target signatures reflect the final scorer. Weights and request aliases work on documented paths. Copy routing is available for eligible inference prefixes. Arbitrary score metadata lacks typed providers. | `_pipeline_sequential.mojo` (`score`), `tests/pipeline/{test_pipeline_score,test_pipeline_density_weights,test_pipeline_cluster_score}.mojo`, `tests/pipeline/{parity,density_weights_parity,cluster_score_parity}.py`. |
| `transform(X, **params)` | Partial. Available when the final child supplies inference transformation. Ordinary calls preserve the static result type. Labeled and selected-output APIs are separate, and eligible copy routes are typed. Arbitrary transform metadata lacks providers. | `_pipeline_sequential.mojo` (`transform`, `transform_table`, `transform_output`), `tests/pipeline/{test_transforming_pipeline,test_pipeline_fit_metadata}.mojo`, `tests/pipeline/{transforming_parity,fit_metadata_parity}.py`. |
| `fit_transform(X, y=None, **params)` | Partial. Prefers the final child's fused training transform, with a fit-then-transform fallback. Also supports training-only transforms. Native overloads cover documented groups, weights and copy combinations. Additional combinations require compatible provider types and explicit forwarding. | `_pipeline_sequential.mojo` (`fit_transform` and output variants), `tests/pipeline/{test_transforming_pipeline,test_pipeline_embedding,test_pipeline_fit_metadata}.mojo`, `tests/pipeline/{transforming_parity,embedding_parity,fit_metadata_parity,supervised_training_transform_parity}.py`. |
| `inverse_transform(X, **params)` | Partial. Optional-target chains invert in reverse order when both steps implement `InverseTransformer`. They route Boolean inverse-copy requests on eligible steps. Supervised `Pipeline` lacks the corresponding inverse conformance and method. | `_pipeline_sequential.mojo` (`TransformerPipeline.inverse_transform`), `_pipeline_contracts.mojo` (slice inverse), `tests/pipeline/{test_transforming_pipeline,test_pipeline_slice_inverse}.mojo`, `tests/pipeline/{transforming_parity,slice_inverse_parity}.py`. |
| `classes_` | Adapted. `classes_()` and `get_classes()` return an owned value in the final classifier's declared representation and class order. Conditional on the classifier trait, also available on eligible borrowed slices. | `_pipeline_sequential.mojo`, `_pipeline_contracts.mojo`, `tests/pipeline/test_pipeline_classes.mojo`, `tests/pipeline/{classes_parity,discriminant_classes_parity,gaussian_process_classes_parity,naive_bayes_classes_parity}.py`. |
| `n_features_in_` | Adapted. Method delegates to the first step via feature-count traits, including an explicit missing-capability error. | `_pipeline_sequential.mojo` (`n_features_in_`, `_pipeline_input_features`), `tests/pipeline/test_pipeline_features.mojo`, `tests/pipeline/compose_parity.py`. |
| `feature_names_in_` | Unsupported. There is no learned input-name provider on the pipeline, including for named-table entry points. Add a shared provider or a table-specific learned-name API. Dense arrays have no column labels. | `_pipeline_sequential.mojo`, [native boundary](../docs/pipeline/sequential.md#current-boundary). |
| `get_feature_names_out(input_features=None)` | Adapted. Forwards an owned `List[String]` through child feature-name providers. A child missing that capability raises an explicit error. | `_pipeline_sequential.mojo` (`_pipeline_feature_names`), `tests/pipeline/test_pipeline_names.mojo`, `tests/pipeline/{parity,steps_parity,passthrough_parity}.py`. |
| `named_steps` | Adapted. `named_steps()` borrows the immediate steps. Keys and membership are dynamic. `get[StepType](name)` needs an expected type. | `src/moxie/_pipeline_contracts.mojo` (`NamedPipelineSteps`), `tests/pipeline/{test_pipeline_steps.mojo,steps_parity.py,negative/pipeline_named_steps_lifetime.mojo}`. |
| `len(pipe)` | Implemented. Counts immediate steps. The flat view counts leaves. | `_pipeline_contracts.mojo` (`PipelineSteps`, `FlatPipelineSteps`), `tests/pipeline/{test_pipeline_steps.mojo,steps_parity.py,three_step_parity.py}`. |
| `pipe[index]`, `pipe[name]` | Adapted. `step[index]()` uses a compile-time position. `named_step[StepType](name)` resolves the name at runtime and checks the expected type. Owned children are mutable through fields. | `_pipeline_contracts.mojo` (`PipelineSteps`, `FlatPipelineSteps`), `tests/pipeline/{test_pipeline_steps.mojo,steps_parity.py,three_step_parity.py}`. |
| `pipe[start:stop]` | Adapted. `slice` and `flat_slice` provide clipped, compile-time, unit-stride bounds and read-only borrows. Slices observe refits through the source and expose eligible inference, scoring, classes and inverse methods. Empty views expose no inference. Training and metadata routing are available through the owning pipeline. | `_pipeline_contracts.mojo` (`PipelineSlice`, `FlatPipelineSlice`), `tests/pipeline/{test_pipeline_steps.mojo,slice_responses_parity.py,slice_inverse_parity.py,slice_score_parity.py,negative/pipeline_slice_lifetime.mojo}`. |
| `get_params(deep=True)` | Adapted. Owned typed `PipelineParams` records have a fixed shape and forward `deep` to children. | `_pipeline_sequential.mojo` (`PipelineParams`, `get_params`), `tests/pipeline/{test_sequential.mojo,parity.py,three_step_parity.py}`. |
| `set_params(**kwargs)` | Adapted. Typed fluent setters take a full record or a typed flat-child update. Name validation precedes updates. A later child error can leave earlier updates applied. Type-changing replacement constructs a new pipeline. | `_pipeline_sequential.mojo` (`set_params`, `set_flat_step_params`), `tests/pipeline/{test_sequential.mojo,parity.py,three_step_parity.py}`. |
| `set_output(transform=None)` | Partial. Eligible children receive the native selection. `transform_output` and `fit_transform_output` return a typed variant, and the explicit table APIs return native labeled data. No pandas or polars binding exists, and the ordinary method's result type is static. | `_pipeline_sequential.mojo` (`set_output`, output methods), `tests/pipeline/{test_pipeline_fit_metadata.mojo,fit_metadata_parity.py}`. |
| `get_metadata_routing()` | Partial. Per-method typed requests and forwarding exist. There is no sklearn `MetadataRouter` graph or global routing mode. Extend the shared method capability before offering new route combinations. | `src/moxie/_pipeline.mojo`, `src/moxie/_pipeline_sequential.mojo`, `src/moxie/metadata_routing.mojo`, `tests/pipeline/{test_pipeline_fit_metadata,test_pipeline_nested_copy_inference}.mojo`. |
| `set_callbacks(*callbacks)` | Unsupported. Pipeline has no public callback setter and does not propagate callback contexts. Shared callback lifecycle and child dispatch are prerequisites. | `sklearn/callback/_callback_support.py`, [porting scope](../docs/families.md#porting-scope). |
| Fitted-state hook and clone | Implemented for the supported compositions. Pipeline checks its terminal estimator with passthrough handling. Clone delegates to each child and preserves any explicit fitted-clone exception such as FrozenEstimator. | `_pipeline_sequential.mojo` (`__sklearn_is_fitted__`, `__sklearn_clone__`), `tests/pipeline/{test_sequential.mojo,parity.py,passthrough_parity.py}`. |
| Estimator tags and rich display | Partial for capabilities, unsupported as sklearn protocols. Typed trait conformance and runtime probability queries cover native capability dispatch. The pipeline has no native aggregate tag record, Python HTML representation or callback visualization. | `src/moxie/pipeline.mojo`, `_pipeline_sequential.mojo`, `tests/pipeline/negative/`. |

Here and below, source filenames beginning with `_pipeline` in the
implementation columns are under `src/moxie/`.

## FeatureUnion and factories

| Reference API | Coverage and Mojo behavior | Implementation and evidence |
| --- | --- | --- |
| `FeatureUnion(transformer_list, ...)`, `transformer_list` | Adapted. Single branch or a recursive typed `UnionPair` tree of `union_step` and sentinel leaves. Execution order is declaration order. Dense Float32 and Float64 inputs and outputs must share a dtype. Sparse stacking and mixed-dtype promotion need storage/return contracts. | `_pipeline_union.mojo` (`FeatureUnion`, `UnionStep`, `UnionPair`), `tests/pipeline/{test_union.mojo,union_parity.py,negative/union_dtype.mojo}`. |
| `"drop"`, `"passthrough"` | Adapted. `UnionSentinel` owns the mode. Drop contributes zero columns. An all-drop result has shape `(n_rows, 0)` and keeps the declared dtype. Passthrough returns owned data and can generate positional feature names after fit. | `_pipeline_union.mojo` (`UnionSentinel`, `_hstack`), `tests/pipeline/{test_union.mojo,union_parity.py}`. |
| `n_jobs=None` | Partial. Serial `None` and `1` supported. Other values raise. A native parallel branch scheduler needs worker ownership, ordering and failure semantics. | `_pipeline_union.mojo` (`_validate_union`), `tests/pipeline/test_union.mojo`. |
| `transformer_weights=None` | Implemented for dense branches. Named branch output is scaled, including passthrough. Unknown names are rejected at construction, parameter update and execution. | `_pipeline_union.mojo` (`_collect`, `_validate_union`), `tests/pipeline/{test_union.mojo,union_parity.py}`. |
| `verbose=False` | Adapted. Boolean branch progress uses native logging. | `_pipeline_union.mojo` (`_report_fit` and sentinel), [union guide](../docs/pipeline/feature-union.md#construct-a-union). Exact log format is unverified and the guide defines a native format. |
| `verbose_feature_names_out=True` | Implemented. Prefixes names by default and rejects duplicates with prefixing disabled. | `_pipeline_union.mojo` (`_named_features`, `get_feature_names_out`), `tests/pipeline/{test_union.mojo,union_parity.py}`. |
| `fit(X, y=None, **fit_params)` | Partial. Fits children without transforming them. Direct and nested optional-target weight providers accept a typed `metadata` dictionary. Fit validates aliases and unset requests before mutating branches. The weighted branch overload has no target argument. Supervised weight providers and arbitrary fit keywords need their own request and forwarding contracts. | `_pipeline_union.mojo` (`fit`, `_fit_branches_with_weights`), `tests/pipeline/{test_union.mojo,union_parity_driver.mojo,union_parity.py}`. |
| `fit_transform(X, y=None, **params)` | Partial. Fused fit/transform or separate fit then transform, with typed copy and sample-weight routes on compatible branches. Arbitrary metadata and grouped training need additional branch providers. Declare a common `target_type` for label-dependent branches, including nested unions. | `_pipeline_union.mojo` (`fit_transform`, `_fit_transform_branches_with_metadata`), `tests/pipeline/{test_union.mojo,union_parity.py}`, `tests/discriminant_analysis/{union_training_weights.mojo,parity.py}`, [union routing guide](../docs/pipeline/feature-union.md#route-sample-weights-during-training-projections). |
| `transform(X, **params)` | Partial. Returns an owned, declaration-ordered concatenation, including the typed Boolean copy route. Other metadata lacks native forwarding. | `_pipeline_union.mojo` (`transform`, `_hstack`), `tests/pipeline/{test_union.mojo,union_parity.py}`. |
| `get_feature_names_out(input_features=None)` | Partial. Returns `List[String]` via branch feature-name traits. The sklearn fallback to names recorded from DataFrame branch outputs requires labeled branch storage, which the union does not accept. | `_pipeline_union.mojo` (`get_feature_names_out`, `feature_names`), `tests/pipeline/{test_union.mojo,union_parity.py}`. |
| `n_features_in_` | Adapted. Method queries first declared branch, including the native passthrough count. A first dropped branch or missing width capability raises. | `_pipeline_union.mojo` (`input_feature_count`), `tests/pipeline/{test_union.mojo,union_parity.py}`. |
| `feature_names_in_` | Unsupported. Dense inputs carry no learned column names. A labeled input and forwarding contract are prerequisites. | `_pipeline_union.mojo`, [union names](../docs/pipeline/feature-union.md#configuration-cloning-and-names). |
| `get_params(deep=True)`, `set_params(**kwargs)` | Adapted. Owned `FeatureUnionParams` record with a fixed recursive shape. `deep` is forwarded to each child. Static types constrain replacement and child errors can leave earlier updates applied. | `_pipeline_union.mojo` (config and parameter types), `tests/pipeline/{test_union.mojo,union_parity.py}`. |
| `named_transformers`, `union[name]` | Partial. Clients access the typed owned branch tree. No name-based view or typed lookup is exported. A typed borrowing accessor could match the existing pipeline name and lifetime contract. | `_pipeline_union.mojo` (`transformer_list`, `UnionPair`, `UnionStep`), [union names](../docs/pipeline/feature-union.md#configuration-cloning-and-names). |
| `set_output(transform=None)` | Unsupported. Union outputs a dense array. A labeled stacking contract and child output propagation are prerequisites. | `_pipeline_union.mojo`, [union scope](../docs/pipeline/feature-union.md#scope-and-evidence). |
| `get_metadata_routing()` | Partial. Native copy and sample-weight discovery are available through method-specific typed providers. No general sklearn routing graph or dynamic payload registry is exported. | `_pipeline_union.mojo` (`get_fit_weight_requests`, copy routing), `src/moxie/metadata_routing.mojo`, `tests/pipeline/test_union.mojo`. |
| Fitted-state hook and clone | Adapted. All active children determine fittedness and clone dispatches to child hooks. Stateless drop and passthrough leaves permit pure identity/empty inference without fit. | `_pipeline_union.mojo` (`__sklearn_is_fitted__`, `__sklearn_clone__`), `tests/pipeline/{test_union.mojo,union_parity.py}`. |
| Estimator tags and rich display | Partial for capabilities, unsupported as sklearn protocols. Trait conformance covers native transformation dispatch. There is no aggregate tag record or estimator HTML renderer. | `src/moxie/pipeline.mojo`, `_pipeline_union.mojo`, `tests/pipeline/negative/union_predict.mojo`. |
| `make_pipeline(*steps, memory=None, transform_input=("X_val",), verbose=False)` | Partial. Two and three typed steps, lowercased names and collision numbering. Three-step products add flat step, slice and parameter access over typed nested storage. One or four-plus arguments lack overloads. Use an explicit typed composition for longer sequences. The three constructor options inherit the gaps above. | `_pipeline_api.mojo` (`make_pipeline`), `tests/pipeline/{test_pipeline_factories.mojo,parity.py,three_step_parity.py}`. |
| `make_union(*transformers, n_jobs=None, verbose=False, verbose_feature_names_out=True)` | Partial. One to three typed branches with inferred names and forwarded options. Use the typed branch tree for larger arities. Zero branches need an explicit empty representation because the native tree supplies the output dtype and target type. | `_pipeline_api.mojo` (`make_union`), `tests/pipeline/{test_pipeline_factories.mojo,parity.py}`. |

Native-only exports include parameter records, pipeline traits and view types,
typed passthrough steps and union branch constructors. See the [public
facade](../src/moxie/pipeline.mojo) and [composition contracts](../docs/pipeline/plumbing.md).
Across both composites, mutation returns a borrow, clone copies configuration,
and names are validated eagerly and again on fit. Child types keep ownership
of fitted state and define failure/reset behavior. Optional capabilities are
expressed as traits or explicit missing-child-capability errors. Experimental
native persistence has no pipeline or union schema. A supported schema would
need typed child schemas and reconstruction without fitting.

## Tracking and PR disposition

There is no original tracking PR, so there are no numbered tracker parts to
close for this family. No `33-*/result.json` or `moxie-ticket-33` checkout was
present at the supplied paths. No implementation PRs were supplied for
disposition. There is no interrupted checkout content or open PR diff to
attribute to this finalization.

| Area from the earlier verification map | Disposition against current source |
| --- | --- |
| Target compatibility and factories | Integrated. `_pipeline_sequential.mojo` bridges ignored targets and `_pipeline_api.mojo` has fixed-arity factories for two or three pipeline steps and one to three union branches. Explicit union `target_type` now supports supervised branches with compatible classifier labels. See `test_pipeline_prefix_target.mojo`, `test_pipeline_factories.mojo` and `three_step_parity.py` in `tests/pipeline/`. |
| Transformer and unsupervised final stages | Integrated with the conditional capabilities above. `TransformerPipeline` supports inversion, optional-target predictors, clusterers, density estimators and training labels. See `test_transforming_pipeline.mojo`, `test_unsupervised_pipeline.mojo` and `test_pipeline_outliers.mojo`. |
| Step access, slices, classes and identity | Integrated. `_pipeline_contracts.mojo` and `_pipeline_sequential.mojo` support typed length, lookup, read-only views, fitted class order and passthrough. See `steps_parity.py`, `slice_responses_parity.py` and `passthrough_parity.py`. |
| Model selection and heterogeneous terminal inputs | Supported for the tested dense typed adapters. `tests/pipeline/{three_step_parity,select_k_best_cv_parity,heterogeneous_compositions_parity,dense_cross_val_predict_parity}.py` cover specific CV/search, tree and GaussianNB paths. A string grid still needs a typed candidate update function, and mismatched storage types still need an adapter. |
| Rich metadata, containers, scheduling and persistence | Open within the limits listed above. Existing routes have concrete shared trait requirements. Remaining routing, callback, cache/export and non-dense paths need their own contracts and reference fixtures. |

The earlier report's two-step supervised-only verdict, missing step/class
access, and lack of typed CV/search examples are historical. The source and
tracked evidence above supersede those claims for the native paths described.

## Validation

The pinned checkout revision and clean status were verified. The focused
reruns below used Mojo 1.0.0 (`ed45d567`) and MAX 26.5.0 from the existing
locked environment. The scikit-learn 1.9.1 wheel supplies supporting
utilities. The comparison scripts execute the specified pinned Python
estimator bodies. The step and passthrough comparisons now load those bodies
directly through `tools/compose_parity_io.py`. Their former wheel byte checks
prevented the comparison in this environment.

| Rerun | Result |
| --- | --- |
| Native `test_union.mojo` and `test_pipeline_factories.mojo` | Pass. Float32 and Float64 union contracts, pre-fit metadata validation, nested aliased weights, repeated fit, fit-only dispatch, and singleton factory naming, output and clone. |
| Native `test_sequential.mojo`, `test_real_pipeline.mojo` and `test_pipeline_{names,features,steps,passthrough,score,probability,decision,samples,prefix_target,fit_metadata}.mojo` | Pass. Sequential execution, lifecycle, real estimators, optional response methods, class-compatible prefixes and typed metadata. |
| Native `test_transforming_pipeline.mojo` and `test_unsupervised_pipeline.mojo` | Pass. Transformer-only and optional-target composition contracts. |
| `tests/pipeline/negative/{union_predict,union_dtype,union_missing_transform}.mojo` | All three failed compilation with the expected capability or dtype diagnostic. |
| `tools/pipeline_checks.py::isolated` | Both isolated consumers built and executed. The module and export collision probes rejected conflicting owners. |
| `tests/pipeline/parity.py` | Pass. Seven sequential cases, core typed responses, five factory naming cases, StandardScaler with SVC, and dense DummyRegressor in both dtypes. |
| `tests/pipeline/union_parity.py` | Pass. 54 matrix comparisons including weighted nested fit and refit, 10 dispatch/state cases, feature names in both dtypes, and metadata rejection. |
| `tests/pipeline/{steps_parity,passthrough_parity,fit_metadata_parity}.py` | Pass. Step/slice and passthrough values agree exactly. Routed isotonic training and output match in both dtypes on these fixtures. |
| `tests/pipeline/transforming_parity.py` | Pass. Forward, inverse, weighted and selected-output projections and exact feature counts in both dtypes. |

Builds used live sources assembled by
`shared/assembly/tools/assemble_family.py` and the family runner's
`mojo build -O3 --fp-mode=contract=off` options. Assembly required a private copy
of the locked environment's `mojo_snappy.mojoc` asset at the manifest's relative
path. The compiler and Python ran from the original environment. Reports and
logs are under ignored `builds/`. Other cited contracts and the earlier
verification report are historical evidence. The broad family run stopped
during build. The table records the focused reruns against the final sources.
