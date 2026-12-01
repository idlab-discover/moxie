# Preprocessing coverage

Reviewed against Moxie main `19b19e5c` and the clean local scikit-learn
1.10.dev0 checkout `4358542a1bd39af2e7e1cbace8b9fed067473c5b`. All 29 names
in the pinned `sklearn/preprocessing/__init__.py` have native dense
implementations. The table records the tested scope, known limits and changes
from this finalization.

## Public API

For each table row, the source is
[`src/moxie/preprocessing/<module>.mojo`](../src/moxie/preprocessing).
Evidence group `g` refers to both
[`families/preprocessing/tests/test_g.mojo`](../families/preprocessing/tests)
and [`families/preprocessing/tests/parity/test_g.py`](../families/preprocessing/tests/parity).
These are the current test sources. See the validation section for reruns.
Feature transformers implement `fit`, `transform`, `fit_transform`,
`get_feature_names_out` and native output selection. FunctionTransformer
requires a configured name rule for feature names and labeled output.
The three label estimators implement `fit`, `transform`, `fit_transform`
and `inverse_transform` on targets.

| Public API | Mojo module / evidence group | Dense coverage and remaining limits |
| --- | --- | --- |
| StandardScaler | `_scalers` / `scalers` | Fit and partial fit with vector/scalar weights, transform and inverse, named numeric tables, mean/variance/scale, feature and sample counts. `n_samples_seen_` is a `SampleCount` record. Refit after changing centering/scaling flags for incremental use, since previous state was accumulated under the old flags. Typed requests and callbacks, as described below. |
| MinMaxScaler | `_scalers` / `scalers` | Fit and partial fit, clip, inverse, `min_`, scale, extrema, range and count. Numeric tables for fit and transform. |
| MaxAbsScaler | `_scalers` / `scalers` | Fit and partial fit, inverse, max absolute values, scale and count. Numeric tables for fit and transform. |
| RobustScaler | `_scalers` / `scalers` | Quantile range, optional centering/scaling and unit variance, inverse, `center_` and `scale_`. Numeric tables for fit and transform. |
| scale | `_scalers` / `scalers` | Centering/scaling with both matrix axes (axis 0 for vectors). Returns an owned result for either `copy` value, as do the other scaling functions. Numerical Python warnings have no function result channel. |
| minmax_scale | `_scalers` / `scalers` | Vectors and both matrix axes, custom feature range. Use a fitted scaler's mutable method for in-place scaling. |
| maxabs_scale | `_scalers` / `scalers` | Vectors and both matrix axes. Use a fitted scaler's mutable method for in-place scaling. |
| robust_scale | `_scalers` / `scalers` | Vectors and both matrix axes, quantile range, optional centering/scaling and unit variance. Use a fitted scaler's mutable method for in-place scaling. |
| Normalizer | `_simple` / `simple` | L1, L2, max, stateless array inference, shape checks after fit, named numeric tables, typed copy requests. |
| Binarizer | `_simple` / `simple` | Strict threshold, stateless array inference, shape checks after fit, named numeric tables, typed copy requests. |
| KernelCenterer | `_simple` / `simple` | Square training kernel, rectangular test kernels, learned `K_fit_rows_` and `K_fit_all_`, generated names, typed copy requests. |
| normalize | `_simple` / `simple` | Three norms, both axes. `normalize[return_norm=True](X)` selects a tuple at compile time. The runtime keyword accepts False and rejects True because the result type would change. Explicit mutable helper for in-place use. |
| binarize | `_simple` / `simple` | Dense threshold and explicit in-place helper. |
| add_dummy_feature | `_simple` / `simple` | Prepended constant feature, Float64 result for supported float inputs. |
| QuantileTransformer | `_quantiles` / `quantiles` | Uniform/normal transforms and inverse, `quantiles_`, `references_`, `n_quantiles_`, subsampling and seeded fits. A caller-owned RNG is a fit overload, since configuration stores an optional seed. Dense `ignore_implicit_zeros` is a no-op with a warning. Fit records one warning per all-NaN percentile slice, including after subsampling. |
| PowerTransformer | `_quantiles` / `quantiles` | Yeo-Johnson and Box-Cox, optional standardization, `lambdas_` and inverse. Python numerical warnings are not reported by native optimization or arithmetic. |
| quantile_transform | `_quantiles` / `quantiles` | Dense transformation with both axes. The array-only helper has no warning result. |
| power_transform | `_quantiles` / `quantiles` | Dense transformation with both power methods and optional standardization. The array-only helper has no warning result. |
| LabelEncoder | `_label` / `labels` | Sorted classes, integer codes, inverse, numeric NaN class and one-column conversion diagnostics. Empty results use stable native types. Mixed missing/string object labels require a different label kind. |
| LabelBinarizer | `_label` / `labels` | Binary, multiclass and numeric multilabel indicators, class order, inverse and threshold. Float score thresholds default to `None` like integer scores. Float label kinds preserve their own dtype for multilabel classes/indicators to satisfy the declared container. |
| MultiLabelBinarizer | `_label` / `labels` | Nested typed lists, explicit/learned classes, dense indicators and inverse, explicit unknown-label warning result. NaN labels are rejected because Python set and sort behavior is not modeled. Use the typed params record to reset classes to None. |
| label_binarize | `_label` / `labels` | Explicit class order, binary/multiclass/indicator outputs, label value validation. Labels/classes need matching types, since there is no heterogeneous NumPy coercion, and NaN in explicit classes is rejected. |
| OneHotEncoder | `_encoders` / `encoders` | Dense indicators, `categories_`, `drop_idx_`, `infrequent_categories_`, inverse, names and explicit warning result. Pass `sparse_output=False`. `feature_name_combiner` supports concat only, with no typed callable contract. Inverse infrequent labels need a string-capable vocabulary. |
| OrdinalEncoder | `_encoders` / `encoders` | Dense ordinal values, missing/unknown codes, inverse, `categories_` and `infrequent_categories_`. Inverse infrequent labels need a string-capable vocabulary. |
| TargetEncoder | `_target_encoder` / `target_encoder` | Binary, continuous and multiclass targets; categories, classes, encodings, target mean, grouped and ungrouped cross-fitting and full-fit inference. Use `get_target_mean()` for a scalar/vector variant. Multilabel-indicator targets remain unsupported by the single-target contract. Splitter coverage and limits below. |
| PolynomialFeatures | `_polynomial` / `polynomial` | Integer or tuple degree, bias/interaction flags, C/F order, expanded names and `n_output_features_`. `powers_()` materializes an owned matrix lazily from the fitted expansion. Refit after changing expansion configuration. |
| SplineTransformer | `_polynomial` / `polynomial` | Uniform, quantile or explicit knots, fit weights and typed requests, extrapolation, missing-value handling, order, expanded names and learned spline records. `BSpline` is a Mojo record. Runtime order/missing changes apply immediately; refit to change basis, extrapolation or bias, since transform and names use the fitted output width. |
| FunctionTransformer | `_function_transformer` / `function` | Typed forward/inverse and optional names callables, validation and inverse-check diagnostics. Keyword payloads are typed records. Feature-name callables receive names only, since the names adapter does not take the estimator. Inverse must return the original input dtype under the native inverse trait. |
| KBinsDiscretizer | `_discretization` / `discretization` | Uniform, quantile, k-means; ordinal and dense one-hot; inverse, weights/typed fit routing, edges and counts. Pass `encode="ordinal"` or `"onehot-dense"`. Learned edge lists use Float64, dense one-hot inverse uses its argument's dtype, and tied weighted samples can differ by sort/relocation order. Nested KMeans convergence warnings are outside the current diagnostics. |

### Shared ergonomic differences

- Numeric feature arrays are typed Float32/Float64 NuMojo matrices. Convert
  integer feature arrays explicitly. Category encoders accept typed
  `CategoricalColumn` lists and supported named-table columns. Each encoder
  handles one domain. Use separate branches for strings, Boolean, Int64,
  Float32 and Float64, and nullable categorical columns for missing strings,
  integers or Booleans. A single column of mixed Python objects has no
  matching native domain. Input and output dtype choices that change static
  types are type parameters. See
  [signature adaptations](../families/preprocessing/tests/api_adaptations.json)
  and the [family API pages](../families/preprocessing/docs/api.md).
- `fit`, `partial_fit` and `set_params` return mutable borrows.
  `get_params` returns a typed record. Clone is unfitted. Arrays obtain
  names through `fit_named` or generated names. Actual named table fits
  record column order. The four scalers expose `get_n_features_in()` for
  generic Pipeline access to their fitted input width. The `copy=`
  constructor parameter is stored as
  `copy_input` to leave `copy()` available. Borrowed transforms return
  owned results. Use the explicit `*_inplace` method where provided.
- `set_output(transform="table")` selects native `ColumnTable` via
  `fit_transform_output` and `transform_output`. Their return type is a
  variant. Ordinary array methods retain their array result. Pandas/polars,
  Python reflection, global Python warning filters, full sklearn tags,
  Python bindings and pickling require shared facilities outside this family.
  The family implements no model serialization schema.
- Fit diagnostics are recorded by QuantileTransformer, KBinsDiscretizer,
  FunctionTransformer, LabelEncoder, MultiLabelBinarizer and TargetEncoder.
  OneHotEncoder and the applicable label estimators expose explicit
  inference diagnostics. Scaler moment, extrema and division warnings
  from the Python oracle currently have no native record. Future work
  should inventory the missing warnings against the pinned source and
  define typed function warning results before adding diagnostics to
  array-only helpers.
- Sparse input/output is separately deferred. Defaults requesting it
  deliberately raise for OneHotEncoder and KBinsDiscretizer. LabelBinarizer,
  MultiLabelBinarizer, `label_binarize`, SplineTransformer and sparse
  FunctionTransformer paths remain subject to the same storage boundary.
  See [dense scope](../families/preprocessing/docs/scope.md).
- `Preprocessor`, `InvertiblePreprocessor`, `OnlinePreprocessor`,
  `TargetPreprocessor` and `TargetEncoderSplits` are native extensions.
  The splitter helper snapshots a cursor or `List[IndexSplit]`. It
  retains explicit training order/repeats and validates holdout coverage.
  See [the base traits](../src/moxie/preprocessing/_base.mojo) and
  [splitter contracts](../families/preprocessing/tests/test_target_encoder.mojo).

## Tracking ticket #1

| Part | Disposition on reviewed main | Evidence and follow-up |
| --- | --- | --- |
| 1. Dense transformers as columns | Implemented. Copyable and FeatureNamesOut are present. | [Family composition contracts](../families/preprocessing/tests/test_composition.mojo), including scaler and expansion steps. For the gallery replay see part 2. |
| 2. Encoders as columns | Implemented for the supported named-table domains, including raw named column inputs. TargetEncoder uses out-of-fold training and full-data inference. | [Ordinal and target encoder contract](../tests/compose/columns/mixed_encoders.mojo), its [pinned comparisons](../tests/compose/columns/mixed_encoders_parity.py), [raw-string one-hot and scaler contract](../tests/compose/columns/mixed_raw_string_categories.mojo), and [table routes](../docs/compose/named-columns.md). The [Titanic notebook](../notebooks/compose/plot_column_transformer_mixed_types.ipynb) named, dtype and search routes have historical evidence in `e5c824d0`, `80f1d22d`, `eae1ffe8` and `20292cb4`. Gallery target-encoding and ensemble examples were outside the focused fixture runs. Replay them in their notebook owners before claiming end-to-end equivalence. |
| 3. Dense Pipeline CV/search | Implemented for the tracked StandardScaler/Ridge case using the typed DenseSupervisedAdapter. The shared `BaseEstimator.Params` contract incorporates the cross-family decision tracked in #3 part 1 and #32 part 1. | [CV/search regression](../tests/compose/pipeline/scaled_ridge_search.mojo), `4bc53f4c`, and the [shared Params contract](../docs/interfaces.md). The ticket's old compiler crash is historical. Gallery digits, scaling importance and TargetEncoder CV replays were outside these focused checks. Validate each gallery path before claiming broader CV/search coverage. |
| 4. Sparse | Deferred by the maintainer to the sparsity backlog. | [Dense scope](../families/preprocessing/docs/scope.md) and [compile-fail sparse input](../families/preprocessing/tests/compile_fail/sparse_input.mojo). Revisit after a supported sparse container and composition contract are available. |
| 5a. Output containers | Native table output implemented. Pandas/polars remain unsupported because the shared output contract is native and owns positional rows. | [Composition API](../families/preprocessing/docs/api.md#composition) and per-group native/parity tests. Any pandas/polars support needs an interop contract and index semantics in a shared owner. |
| 5b. Metadata | Partial. StandardScaler fit/incremental weights and transform/inverse copy, Spline/KBins fit weights, Normalizer/Binarizer/KernelCenterer forward copy, and TargetEncoder grouped training work through typed contracts and opted-in parents. | [Shared request contracts](../docs/interfaces.md#sample-weight-requests), [pipeline copy parity](../tests/pipeline/transforming_parity.py), [column routing](../tests/compose/columns/column_group_routing.mojo). Generic arbitrary Python metadata, resolver hooks and universal forwarding remain outside the typed routing model. Extend each typed route at its owner with a composed contract. |
| 5c. Callbacks | Native StandardScaler fit tasks with begin/end and optional setup/teardown are implemented, including incremental fit. | [Callback API](../families/preprocessing/docs/api/scalers.md#fit-callbacks), scaler contracts and parity. Full Python callback registry, mutable context dictionaries and config behavior need a shared callback design. |
| 5d. TargetEncoder splitter objects | Implemented for integer/None, KFold, StratifiedKFold, group/stratified group, leave-one and leave-p, predefined, repeated, shuffle variants, and explicit snapshots. | [Splitter matrix](../families/preprocessing/docs/api/encoders.md#targetencoder) and target encoder tests. Each row must be tested once, so leave-p greater than one, multiple repeats and TimeSeriesSplit cannot produce cross-fitted output. Shuffle split collections must happen to form a full partition. Plain fit ignores splits. Use a snapshot for custom splitter cursors since the static variant cannot store arbitrary Python splitters. |
| 6a. normalize return type | Resolved with a documented adaptation. | Compile-time `return_norm` parameter preserves both static result types. [Simple contracts](../families/preprocessing/tests/test_simple.mojo), [parity](../families/preprocessing/tests/parity/test_simple.py). |
| 6b. Spline transform configuration | Partial by design. | Live order and missing handling have native and parity cases. Refit for basis-dependent changes so values and names agree with learned width. [Spline adaptations](../families/preprocessing/docs/api/polynomial.md#native-adaptations). |
| 6c. Polynomial exponents | Retained the owned, on-demand method. | [Polynomial contracts](../families/preprocessing/tests/test_polynomial.mojo) and parity. A method preserves the lazy allocation and unfitted error for typed callers. |
| 6d. Target means | Resolved with a shape-aware accessor. | `get_target_mean()` returns a scalar or vector. `target_mean_` retains its vector type. See `test_target_mean_shape_and_ownership` and the pinned comparisons. |
| 6e. Warning channel | Partial. | See the diagnostics list above. Fit records and explicit inference results replace process-wide emission. Unmapped nested/numerical diagnostics require an explicit policy and oracle cases. |

### Remaining family work

- Add a typed callable to OneHotEncoder using the FunctionTransformer pattern.
  Preserve the default concat names and test category and infrequent values,
  clone, and name forwarding through mixed tables. For numeric inverse
  vocabularies, agree on a typed representation for the string infrequent
  marker before implementing it.
- If multilabel TargetEncoder or nullable string targets are in scope, define
  the target kind and resulting feature order first. Compare learned encodings,
  cross-fitted dtype/shape and unseen values against pinned sklearn.
- Check explicit NaN classes in `label_binarize` against the pinned reference
  for empty, binary and multiclass targets. The native validator currently
  rejects those classes before it builds the output.
- For KBinsDiscretizer, cover unequal weights on tied samples with an oracle
  test and document the expected stable order across platforms. A separate
  inverse API would be needed to offer sklearn's unconditional Float64 result
  for dense one-hot while retaining the existing dtype-preserving method.
- Keep on-demand polynomial powers, a fitted spline basis and a compile-time
  normalize return shape as explicit native contracts. If mutable functional
  scalers are needed, add dedicated mutable entry points with rank/axis tests.

## Implementation PR #250

The [open PR](https://github.com/idlab-discover/moxie/pull/250) is titled
“TargetEncoder accepts leave-one-row and leave-one-group splitters”. The body
describes leave-p work from a different branch. The actual GitHub patch and
`git diff main...10793ffe` contain the single-repeat CV change
`10793ffe`. The GitHub and Git patches have the same stable patch ID.
Git range-diff matches it patch-for-patch to `28e3b23b` on
main, including splitter manifest entries, TargetEncoder dispatch, native and
pinned parity cases, docs and the mixed-column bridge. The current native
`test_repeated_cv` and parity cases cover both repeated splitter types,
configuration copying and rejected multiple repeats. The pinned cases include
seeded and unseeded CV.

The body-described work `a1ae6d47` is patch-equivalent to `d320a74b` on main.
`_target_encoder.mojo` accepts `LeavePOut(1)` and `LeavePGroupsOut(1)`,
requires the appropriate groups during grouped cross-fitting, and rejects
larger counts before enumerating combinations. `test_leave_p_cv`, the target
encoder pinned comparisons and the `leave_p_out` mixed-column test cover
the corresponding paths. No unique diff or unresolved implementation
remains in PR #250. Administrative closure can cite both main commits.
The interrupted sibling worktree was clean. Its tip `e2f88c7c`
(StandardScaler scalar table weights) is already in reviewed main.
Delivery reports were used to locate candidate changes and evidence.

## Validation

- This review checked the pin, current exports, PR patch/range-diff and
  interrupted branch against main. `deferred_surface.py --require-complete`
  and `sync_manifests.py --check` passed. The baseline `api_surface.py`
  failed at its export-set assertion because it counts the native-only
  `TargetEncoderSplits` among scikit-learn's public names. The repaired
  checker passed all 29 signatures with nine documented parameter adaptations.
- Reran TargetEncoder's native contract and its 1,590 pinned comparisons.
  The mixed encoder native executable and pinned driver matched values,
  feature names, output spans and warnings exactly. The family
  `test_composition.mojo` contract passed for pipelines, nested pipelines,
  ColumnTransformer and clone. The scaled Ridge native
  executable and `tests/compose/pipeline/mixed_ridge_search_parity.py`
  (scaled case only) matched the chosen index and alpha exactly. Fold scores
  and predictions agreed within the case's `rtol=atol=1e-12` tolerance
  (maximum observed error `3.55e-15`).
- Compiled and ran the label and quantile native contracts after their API
  fixes. Pinned labels parity passed 642 checks, including omitted versus
  explicit thresholds on floating scores. Pinned quantiles parity passed
  1,807 checks, including exact warning category, message and order on
  Float32/Float64 inputs with all-NaN full columns and sampled slices.
- Reran the native scaler contract and 1,985 pinned scaler comparisons,
  including scalar and vector weights for matrix-backed table training
  and incremental updates in both dtypes. See `test_standard_scaler_scalar_weight_table`
  and `test_standard_scaler_partial_fit_table`.
- Native checks use Mojo 1.0.0 and MAX 26.5.0 from the existing locked
  environment. Family parity uses `tests/parity/overlay.py` with the pinned
  sources, rebuilt preprocessing extensions, and the 1.9.1 wheel for other
  compiled extensions. Compose's scaled Ridge comparator loads the relevant
  pinned modules over the support wheel. The private dependency assembly used
  the live root manifest paths and the existing environment's Snappy artifact.
- Historical evidence includes the October verification report's 12,491
  parity comparisons and 135 notebook checks, plus subsequent delivery
  runs. See the external `output/family-verification/results/preprocessing.md`
  and `output/ticket-run-20261125/01-*/result.json` reports for their
  revisions and commands. The notebooks and all-family checks were
  outside this focused review.
