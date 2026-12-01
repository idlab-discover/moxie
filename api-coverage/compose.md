# Compose API coverage

Tracking PR #2. Source audit at Moxie `22f925af`, with the same compose,
compose-contract and pipeline-sequential files as the local `origin/main`
snapshot at `ef911e56`. The reference checkout is scikit-learn 1.10.dev0 at
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. Its four public exports are listed
in `sklearn/compose/__init__.py`. All four have native Mojo implementations
for the supported inputs. Administrative closure retains the follow-ups below.

Paths in the table are relative to the repository root unless identified as
scikit-learn files. Implemented means the described scope is present in
source. Adapted denotes a typed Mojo interface or behavior. Partial denotes a
remaining reference gap. Evidence paths identify tracked contracts or
comparisons. The validation section records which comparisons were rerun.

| Public API or member | Coverage and Mojo behavior | Implementation and evidence |
| --- | --- | --- |
| `ColumnTransformer(transformers, ...)` | Adapted. Typed heterogeneous entry list with 0–8 convenience arguments and explicit `ColumnCons` for larger lists. Static types constrain replacement. Components must be copyable and agree on target and dense output dtype. | `src/moxie/compose/_column_transformer.mojo` (`ColumnEntry`, `ColumnCons`, `ColumnTransformer`); `tests/compose/columns/contracts.mojo`; `tests/compose/negative/missing_blocks.mojo`. |
| `columns` entry key | Adapted. Positions, negative indices, repeats, slices, masks, names, name lists and inclusive name slices. Scalar keys preserve the rank-one contract. Array callables evaluate at fit and require numeric-only input. A native dtype selector can read a mixed schema. A general callable receiving a heterogeneous table is unavailable through the array callable signature. | `src/moxie/compose/_column_keys.mojo` (`ColumnKey`), `src/moxie/compose/_column_transformer.mojo` (`Columns`, `_ColumnSource`); `tests/compose/columns/{contracts,named,mixed}.mojo` and `tests/compose/columns/{parity,named_parity,mixed_parity}.py`. |
| `remainder="drop"`, `"passthrough"`, estimator | Implemented for compatible dense branches. Numeric passthrough uses the table float dtype. Categorical and text columns need a compatible encoder or vectorizer to produce a dense block. The pinned constructor has no `force_int_remainder_cols` argument. | `src/moxie/compose/_column_transformer.mojo` (`_remainder_key`, `_fit_transform`); `tests/compose/columns/contracts.mojo`; `tests/compose/models/real_parity.py`. |
| `sparse_threshold=0.3`, `sparse_output_` | Partial. Threshold is validated and wholly dense output reports false. Sparse storage, stacking and density dispatch remain deferred by the maintainer. | `src/moxie/compose/_column_transformer.mojo` (`_validate_params`, `_hstack`); `tests/compose/columns/{contracts.mojo,parity.py}`; [dense scope](../docs/compose/scope.md). |
| `n_jobs=None`, `transformer_weights=None`, `verbose=False` | Adapted. MAX CPU workers preserve declared output order. Branch weights scale outputs by name. Verbose mode uses reference-style processing messages. | `src/moxie/compose/_column_transformer.mojo` (`_workers`, `_scaled`, `_elapsed_message`); `tests/compose/columns/{contracts.mojo,parity.py}`. |
| `verbose_feature_names_out=True`, `get_feature_names_out(input_features=None)` | Partial. Boolean, typed callable and plain named-field templates with escaped braces are supported. Full Python format conversions/specifiers are unavailable in the native formatter. Components need compose or shared `FeatureNamesOut` conformance. Names derive from the fitted schema or positional `x0…`. | `src/moxie/compose/_column_transformer.mojo` (`FeatureNamesOutOption`, `_format_name`, `get_feature_names_out`); `tests/compose/columns/{contracts.mojo,named.mojo,mixed_parity.py}`. |
| `fit`, `fit_transform`, `transform` | Adapted. Fluent fit, owned dense outputs, named inference aligns required columns and ignores extras. Failed fits preserve learned state. Training uses the component's typed supervised fit-transform or unsupervised fit then transform. Routing is limited to the supported typed routes below. | `src/moxie/compose/_column_transformer.mojo` (`ColumnTransformer`, `_fit_transform`, `_transform_named`); `tests/compose/columns/{contracts.mojo,named_parity.py,mixed_parity.py}`; `tests/compose/models/real_parity.py`. |
| `get_params(deep=True)`, `set_params`, clone | Adapted. Typed records hold unfitted component configurations. Static replacement uses `set_transformer[T]`, nested updates use `set_transformer_params[T]` or `remainder_params=`. Record replacement can clear optional settings. Clone discards learned state. | `src/moxie/compose/_column_transformer.mojo` (`ColumnTransformerParams`, parameter methods, `__sklearn_clone__`); `tests/compose/columns/{contracts.mojo,parity.py}`. |
| `transformers_`, `named_transformers_`, `ct[name]` | Adapted. `transformers_()` returns records with selection and state/mode. Fitted passthrough is a mode instead of a Python identity estimator. `named_transformers_[T](name)` returns a typed copy of the fitted or unused configured estimator. Look up modes through the records. | `src/moxie/compose/_column_transformer.mojo` (`TransformerRecord`, accessors); `tests/compose/columns/{contracts.mojo,parity.py}`; `tests/compose/models/real_components.mojo`. |
| `output_indices_`, `n_features_in_`, `feature_names_in_` | Adapted. Optional fitted state. Output spans are half-open, and omitted branches contribute zero spans when a layout exists. No blocks yields no layout. Names are present after named-table fit. | `src/moxie/compose/_column_transformer.mojo` (`_output_indices`, fitted-state publication); `tests/compose/columns/{contracts.mojo,named_parity.py,mixed_parity.py}`. |
| `set_output(transform=None)` | Partial. `"default"` and native `"table"` select the result of `fit_transform_output` and `transform_output`, which return a typed variant. Explicit table methods return an owned labeled numeric table. Ordinary transform methods retain static array returns. Python pandas/polars containers and recursive Python `set_output` are outside the native container contract. | `src/moxie/compose/_column_transformer.mojo` (`set_output`, table/output methods); `tests/compose/columns/{mixed.mojo,mixed_parity.py,column_terminal_output.mojo}`. |
| `get_metadata_routing`, fit/transform metadata | Partial. No sklearn routing graph. Typed training weights and Boolean copy flags, named-table training groups and inference copy flags cover compatible requests. Group routes cannot share a branch with weights or copy under the current groups-only component contract. Arbitrary metadata and nested combinations require corresponding shared capabilities. | `src/moxie/compose/_column_transformer.mojo` (routing methods, `FitContext`); `tests/compose/columns/{column_positional_routing.mojo,column_group_routing_parity.py,column_group_projection_pipeline_parity.py,column_group_transformer_fit_parity.py}`. |
| `ColumnTransformer` estimator tags and HTML display | Unsupported as Python protocols. Mojo traits encode capabilities and Compose has no estimator HTML renderer. | No Python tag or rich display export in `src/moxie/compose`. [Column scope](../docs/compose/columns/scope.md). |
| `make_column_transformer(*transformers, remainder, sparse_threshold, n_jobs, verbose, verbose_feature_names_out)` | Adapted. Typed unnamed entries with up to eight convenience arguments. Labels use lowercase estimator names or string modes with duplicate numbering. Constructor options inherit the limitations above. | `src/moxie/compose/_column_transformer.mojo` (factory overloads, `_auto_names`); `tests/compose/columns/contracts.mojo`; `tests/compose/models/real_positional.mojo`. |
| `make_column_selector(pattern=None, *, dtype_include=None, dtype_exclude=None)` and `__call__` | Partial. Native table/schema dtype filtering via lists of dtype names returns a `ColumnKey`. Unnamed arrays raise. Native integer, Boolean, category and string kinds are supported alongside float kinds. Pandas dtype objects are outside the native schema, and regex explicitly raises because the build has no shared native regex facility. | `src/moxie/compose/_column_keys.mojo` (`make_column_selector`); `tests/compose/columns/{named.mojo,named_parity.py,mixed_parity.py}`. |
| `TransformedTargetRegressor(regressor=None, transformer=None, func=None, inverse_func=None, check_inverse=True)` | Adapted. Static regressor and transformer types default to LinearRegression and the compose-local identity/function transformer. Typed forward and inverse functions must be paired and exclusive with a transformer. Inverse checks warn on sampled round trips. | `src/moxie/compose/_target.mojo` (`TransformedTargetRegressor`, `TargetFunctionTransformer`); `tests/compose/target/{contracts.mojo,parity.py}`; `notebooks/compose/plot_transformed_target.ipynb`. |
| `fit(X, y, **fit_params)`, `predict(X, **predict_params)` | Partial. Fluent transactional fit with rank-one and rank-two dense targets, clone-on-fit, inverse prediction and target rank restoration. Direct weights and typed fit-weight requests work on compatible regressors. Arbitrary fit/predict metadata needs additional shared routing capabilities. Sparse X remains deferred; sparse y is rejected by sklearn too. | `src/moxie/compose/_target.mojo` (`fit`, `fit_with_routed_weights`, `predict`); `tests/compose/target/{contracts.mojo,parity.py}`; `tests/compose/pipeline/mixed_ridge.mojo`. |
| `score(X, y, sample_weight=None)` | Adapted. Uniform-average R² after inversion with Float64 accumulation. Both implementations require rank-one array weights. All-zero weights raise `ValueError`; cancelling signed weights raise `ZeroDivisionError` when normalization is needed. There is no scalar-weight overload in the typed score signature. | `src/moxie/compose/_target.mojo` (`_r2_score`); `tests/compose/target/{contracts.mojo,parity_driver.mojo,parity.py}`; reference `sklearn/metrics/_regression.py::r2_score` and `sklearn/utils/validation.py::_check_sample_weight`. |
| `regressor_`, `transformer_`, `n_features_in_`, `feature_names_in_` | Adapted. Optional fitted components publish together. Fitted width comes from a dense matrix or the native table schema, and is available through `get_n_features_in()`. Matrix-regressor table overloads require a homogeneous matrix-backed table and check prediction names and order. A table-typed regressor receives mixed input directly and owns its inference validation. | `src/moxie/compose/_target.mojo` (`_commit`, table overloads, feature count getter). `tests/compose/test_public_api.mojo`, `tests/compose/target/ridge_search_parity.py` and `tests/compose/pipeline/{mixed_ridge.mojo,mixed_ridge_parity.py}`. |
| `get_params(deep=True)`, `set_params`, clone | Adapted. Typed records and nested `regressor_params=` and `transformer_params=`. Record setter resets optionals. Clone retains configuration and clears learned state. | `src/moxie/compose/_target.mojo` (record, setters, `__sklearn_clone__`); `tests/compose/target/contracts.mojo`. |
| `get_metadata_routing`, estimator tags and HTML display | Partial for routed fit weights. sklearn's routing graph, Python tag object and rich display have no compose binding. Typed traits supply capability checks. | `src/moxie/compose/_target.mojo` (fit-weight requests and fitted-state hook); `tests/compose/pipeline/mixed_ridge.mojo`; [target scope](../docs/compose/target/scope.md). |

Mojo-only exports include `ColumnTable`, `ColumnSchema`, `TableColumnTransformer`,
`TargetFunctionTransformer`, entry/key/parameter and fitted-record types, and
composition extension traits. The actual exports are in
`src/moxie/compose/__init__.mojo` and `DEPENDENCIES.json`. The table owns
storage and can take rows while preserving schema and categorical domains.
Numeric branches cast into their declared floating dtype, so wide Int64
values and Float64 values in a Float32 branch can round. Categorical routing
preserves the original domain and identities. Typed categorical inputs
require one domain per branch. Raw text uses a scalar selection. See
[the table contract](../docs/compose/named-columns.md) and
`tests/compose/columns/{table_rows,mixed_integer_columns,mixed_raw_float_categories,mixed_raw_string_categories,mixed_text}.mojo`.
`tests/compose/test_family.mojo` checks trait conformance with doubles.

For general table selectors, add a typed table or schema callable overload and
exercise it with reordered mixed columns. The existing array callable cannot
represent heterogeneous input. For advanced feature-name formatting, use the
typed formatter callback today. Any broader string support would need a native
formatting contract and parity for conversions, format specs and malformed
templates.

## Tracker disposition

| Part | Disposition and follow-up |
| --- | --- |
| 1. Mixed-type tables and categorical components | Implemented for native owned numeric, raw string and typed categorical tables. `src/moxie/compose/_table.mojo` and `_column_transformer.mojo` route numeric, categorical and scalar text branches. `tests/compose/columns/mixed_parity.py` compares fitted and inference outputs, names and spans. `mixed_encoders_parity.py` covers dense categorical encoder paths and `mixed_text_parity.py` covers CountVectorizer composition in the same directory. The mixed-types notebook runs numeric impute/scale and one-hot/selection branches in a single transformer. Pandas extensions and other gallery replicas need their own fixtures because this evidence covers the tracked compositions and supported domains. |
| 2. Feature names from other families | Shared trait adoption is present for the listed decomposition estimators, cluster estimators, kernel feature maps, BernoulliRBM, FeatureUnion and feature selectors. Evidence: `tests/compose/columns/mixed_{feature_union,cluster_names,fourier,additive_chi2,kernel_maps,rbm,truncated_svd,incremental_pca,kernel_pca,fastica,factor_analysis,minibatch_nmf,lda,sparse_coder}.mojo`; selector integration in the mixed-types notebook and selector contracts under `tests/feature_selection`. The cluster fixture exercises KMeans and FeatureAgglomeration composition. Check each owning selector/cluster estimator in a real composition if broad end-to-end coverage is needed, since declarations and single-estimator name tests exercise a smaller contract. Future components need the shared trait to participate. |
| 3. Transformer-only pipeline entry | Implemented. `src/moxie/_pipeline_sequential.mojo` supplies the typed transformer pipeline built by `src/moxie/pipeline.mojo`. `tests/compose/columns/{mixed.mojo,mixed_parity.py}` and the mixed-types notebook exercise real impute/scale inside one transformer. Native steps must agree on intermediate and target types. |
| 4. CV and search | Implemented for the requested Ridge compositions through typed adapters and parameter callbacks. `tests/compose/pipeline/{mixed_ridge_cv.mojo,mixed_ridge_search.mojo,mixed_ridge_search_parity.py,scaled_ridge_search.mojo}` cover the column-prefix cases; `tests/compose/target/{ridge_search.mojo,ridge_search_parity.py}` covers transformed-target Ridge. Generic Python-style estimator calls and dynamic parameter assignment are outside these typed adapters. Extend the model-selection adapter surface for additional inputs/scorers. |
| 5. RidgeCV and LogisticRegression | Both native owners now ship the estimators in `src/moxie/linear_model/{_ridge_cv,_logistic}.mojo`. The target notebook selects RidgeCV alpha natively; the mixed-types notebook uses LogisticRegression. Synthetic dataset stand-ins remain where the notebooks avoid external downloads. Download-backed gallery replication remains unverified. |
| 6. Regex selector | Open. `src/moxie/compose/_column_keys.mojo` raises explicitly when a pattern is supplied. Adopt a shared native regex facility first, then compare search semantics, flags/Unicode behavior and invalid patterns with pinned sklearn/pandas. |
| 7. Ergonomics and compiler cost | Explicit `ColumnEntry[Component, dtype]` is documented in [the column API](../docs/compose/columns/api.md) and exercised by the Float32 contract. The static typing remains. Compiler specialization cost is outside this finalization. Existing [compiler notes](../docs/compose/columns/compiler-cost.md) and the split entry points describe historical evidence. |
| 8. Shared sklearn facilities | Native labeled/configured output is implemented. Typed weights, copy flags and groups have focused contract coverage, with combinations restricted by child traits and supported pipeline topology. See `tests/compose/columns/column_*routing*.mojo` and `column_group_*_parity.py`, and `tests/compose/pipeline/mixed_ridge.mojo`. Keep sparse storage/density selection in the deferred sparsity backlog. Cross-family follow-ups are arbitrary metadata and graph inspection, Python containers and HTML display. Those need shared routing, container or display contracts. |

## Delivery and PR disposition

The supplied open implementation PR list is empty. Tracking PR #2 can close
administratively with the residual items above available as follow-ups.
The read-only `moxie-ticket-02` checkout had a clean worktree and ended at
`e1c1635d`, which is an ancestor of the audited HEAD. The delivered
`tests/compose/columns/column_group_transformer_fit.mojo` and
`column_group_transformer_fit_parity.py` match the audited versions. The
pipeline owner subsequently edited its implementation. There was no unique
uncommitted tree change to salvage from that checkout.

## Validation

Finalization assembled the current local sources from `DEPENDENCIES.json`
using `shared/assembly/tools/assemble_family.py`. It reused the existing
locked environment at `../moxie/.pixi/envs/default` (Mojo 1.0.0, MAX 26.5.0) and built
selected drivers with the root build's `-O3 --fp-mode=contract=off` flags.
The assembly manifest expects the locked environment's `mojo_snappy.mojoc`
at the ignored in-tree `.pixi/envs/default/lib/mojo` path. Only that bundle
was copied into the worktree for assembly.
The comparison scripts checked the pinned local oracle. Their support wheel
supplied the Python package and compiled utilities.

| Rerun | Result |
| --- | --- |
| `tests/compose/test_public_api.mojo`, `tests/compose/columns/contracts.mojo` | Public export and named-target contract passed. All 13 column contracts passed. |
| `tests/compose/columns/{named,table_rows}.mojo` | Named selection, regex rejection, inference alignment and native row selection contracts passed. |
| `tests/compose/negative/{missing_predict,missing_blocks}.mojo` | Compilation rejected both fixtures with the expected missing capability diagnostics. |
| `tests/compose/columns/{parity,named_parity}.py` | 52 positional cases including 30 errors. All 14 named cases matched exactly. |
| `tests/compose/columns/mixed_parity.py::check_mixed` using `mixed.mojo` | String one-hot output, names and spans matched exactly. Numeric columns passed at `1e-12`. |
| `tests/compose/columns/{mixed_text_parity,mixed_encoders_parity}.py` | Both text selection paths matched. Ordinal and target encoding values, names, spans and warnings matched exactly. |
| `tests/compose/columns/{column_group_routing_parity,column_group_transformer_fit_parity}.py` | 13 grouped-column outputs matched exactly. Seven transformer-pipeline joint metadata outputs passed, including the contract from `e1c1635d`. |
| `tests/compose/target/{contracts.mojo,parity.py}` | All 14 native contracts and 48 pinned comparisons passed in the documented tolerances. The cases include 18 expected errors. The new fixture reproduced the original all-zero score-weight failure before the fix. |
| `tests/compose/target/ridge_search_parity.py` | Transformed-target Ridge fold scores and predictions passed. The best candidate and alpha matched exactly. |
| `tests/compose/pipeline/mixed_ridge_search_parity.py` | Both scaled dense and mixed-table pipeline searches passed. The best candidate and alpha matched exactly. |
| `tests/compose/pipeline/mixed_ridge_parity.py` using `mixed_ridge.mojo` and `mixed_ridge_cv.mojo` | All 16 mixed Ridge and 8 transformed-target RidgeCV outputs passed. The wrapper's fitted width and ordered input names matched exactly. Native contracts checked metadata after cloning and successful and rejected refits. |

The October family verification, November 02-series delivery reports,
notebook outputs and other cross-family comparisons cited above are
historical. The checks here focus on API contracts, representative dense
and mixed compositions, and the changed behavior. They do not establish
full parity or rerun every component, notebook or gallery example.
