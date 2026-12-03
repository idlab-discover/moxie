"""UNIMPLEMENTED parity test: mixed-table `ColumnTransformer` compositions (26 case families) vs scikit-learn.

Intent: Moxie `ColumnTransformer`/`Pipeline`/`make_column_selector` over mixed tables (numeric, categorical,
object/string, int64, bool, float32 columns; NaN and None missing values; reordered and extra query columns) must
match scikit-learn: fit_transform and transform values, state kept after a failed refit, `get_feature_names_out`,
`output_indices_`, pandas output (`set_output(transform="pandas")`: DataFrame, names, float64 dtypes, index),
and metadata routing (aliased `sample_weight`/`copy` requests, unknown kwarg -> TypeError, wrong length ->
ValueError, unrequested -> UnsetMetadataPassedError). This file was also a shared helper: its module-level oracle
handles (`compose`, `pipeline`, `impute`, `data`, `encoders`, `io`, `ROOT`) were imported by
tests/compose/pipeline/mixed_ridge_parity.py and tests/compose/pipeline/mixed_ridge_search_parity.py.

Common check (`check_composition`): default base model is ("num", make_pipeline(SimpleImputer(median),
StandardScaler()), selector(dtype_include="number")) + ("cat", OneHotEncoder(sparse_output=False,
handle_unknown="ignore"), selector(dtype_include="category")); base train age=[10,nan,30,40,20],
color=[red,blue,red,amber,blue]; test reordered with age=[35,nan,15], color=[green,None,red]. Native labels always
include fit, transform, after_failed_refit plus per-case extras (after_fit, after_dtype_change, cloned_transform,
...). First `numeric_width` columns compared with tolerance, remaining (one-hot) columns exact; names and spans
exact. `CopyProbe` test double: no-op fit, transform(copy) writes +10/-10 into flat/iat cell 1, name passthrough.

Scenarios (native case = .mojo name; numeric_width; extras):
- mixed: base model, labeled pandas output; extra labeled_transform.
- mixed_numeric_categories: int64 "product" with 2**53, 2**53+1, -2 as one-hot categories via
  selector(dtype_include=["int64","category"]), numeric via "floating"; extras with_extra_categories, after_fit.
- mixed_raw_float_categories: raw float columns rating (with NaN) and band one-hot encoded by name, age numeric;
  unseen 7.5/9.5 in test.
- mixed_raw_string_categories: object columns color=["red","","bleu","cafe"(accent),""], group with None; rows
  reordered/duplicated via `_safe_indexing` (train [3,0,1,1,4,2], test [2,1,0,2]); selector(dtype_include=object);
  test has extra "unused" column; extra after_fit.
- mixed_categorical_impute / mixed_numeric_impute: cat branch = make_pipeline(SimpleImputer(most_frequent),
  OneHotEncoder); columns color (with None), an all-missing "empty" categorical, shape; numeric=True variant maps
  categories to floats (1.5..6.5); extra after_fit.
- mixed_float_columns: float32 "rating" + float64 age numeric (width 2); extras after_fit, after_dtype_change.
- mixed_integer_columns (width 2, labeled): int64 count (test contains 2**53+1); selector checks for
  int/int64/integer/signedinteger/floating/unsignedinteger/number-minus-integer; num = make_pipeline(CopyProbe
  copy="train_copy", SimpleImputer(median), StandardScaler copy="scale_copy" sample_weight="scale_weight"),
  remainder = StandardScaler(copy="remainder_copy", sample_weight=False); unset remainder request ->
  UnsetMetadataPassedError on transform(copy=False); wrapped = make_pipeline(model, StandardScaler(no mean/std,
  sample_weight="terminal_weight")); extras after_fit, after_dtype_change, typed_array, adapted, reset; routed
  transform outputs routed_false/parallel/adapter/table/selected/unused_remainder/adapter_table/adapter_default;
  weighted training outputs (weighted_fit, *_parallel/adapter/table/dense variants, weighted_transform,
  weighted_after_failed_refit, weighted_after_fit) must differ from unweighted; joint_pipeline_* (fit,
  after_invalid_refit, no_copy, no_weights), weighted_pipeline_*, terminal_only_pipeline_fit, joint_columns_*
  (dense, table, after_fit, after_invalid_refit), copy_pipeline_* (fit_true, fit_false, after_fit,
  after_failed_refit).
- column_terminal_output (width 2): make_pipeline("passthrough", columns) with CopyProbe "branch_copy" and scaler
  "branch_weight" in the num branch; default vs pandas output for transform and fit_transform, copy flag cell
  [0,1] == +/-10, DataFrame names and index; TypeError on unknown kwargs; 14 outputs (default_false,
  explicit_true, configured_false, explicit_true_mutable, unrouted, train_default_false, train_explicit_true,
  train_configured_false, after_invalid_training, weighted_table, weighted_table_true, weighted_configured_false,
  after_weighted_fit, weighted_default).
- column_training_copy_float32/64 (exact): X = zeros((2,4))[:, ::2] (strided), positional and named;
  ColumnTransformer([("left", make_pipeline(CopyProbe left_copy, StandardScaler(no mean/std, copy="unused_copy",
  sample_weight="train_weight")), [0])], remainder=CopyProbe right_copy); joint flags, nested
  ColumnTransformer([], remainder=model), pipeline with terminal ColumnTransformer([], remainder=CopyProbe
  final_copy); labels serial/parallel/labeled/adapter_*/pipeline_*/joint_pipeline_* x {_true,_false},
  empty_remainder; UnsetMetadataPassedError and TypeError paths; input X must stay all-zero (no mutation).
- column_supervised_metadata_float32/64 (exact): outer Pipeline([("identity","passthrough"), ("tail",
  make_pipeline(ColumnTransformer([("left", make_pipeline(CopyProbe train_copy, StandardScaler scale_weight),
  [0])]), IsotonicRegression().set_fit_request(sample_weight="model_weight")))]); X=zeros((2,1)), y=[0,8],
  w=[1,3]; predict and fit_transform variants -> cases supervised_training_metadata/_projection with positional,
  branch_mean, named, after_invalid_refits, empty_copy, empty_weights.
- mixed_boolean_columns (width 2): bool "active" + age via selector(dtype_include=["number","bool"]); selector
  checks for bool/number/exclude bool; extra after_fit.
- mixed_cluster_names (width 3): ("pool", FeatureAgglomeration(n_clusters=1)), ("distance", KMeans(n_clusters=2,
  init=[[2,4],[16,18]], n_init=1, random_state=0)) on numeric columns, ("cat", OneHotEncoder, [color]);
  class-prefix feature names.
- mixed_feature_union (width 3, labeled): num = make_pipeline(SimpleImputer(median), make_union(StandardScaler(),
  PCA(n_components=1, svd_solver="full"))).
- mixed_fourier (width 4, labeled): make_union(RBFSampler(n_components=2, random_state=17),
  SkewedChi2Sampler(n_components=2, random_state=23)) after median imputation; bounded inputs (ages 1..4).
- mixed_additive_chi2 (width 6, labeled): AdditiveChi2Sampler() after median imputation (non-negative inputs incl.
  zeros); extra cloned_transform.
- mixed_kernel_maps (width 7, labeled): make_union(Nystroem(gamma=0.25, n_components=2, random_state=17),
  PolynomialCountSketch(coef0=1.0, n_components=5, random_state=23)); extra cloned_transform.
- mixed_rbm (width 2, labeled): BernoulliRBM(n_components=2, batch_size=2, n_iter=3, random_state=17) on [0,1]
  data; extra cloned_transform.
- mixed_truncated_svd (width 1, labeled): TruncatedSVD(n_components=1, random_state=17).
- mixed_incremental_pca (width 1, labeled): IncrementalPCA(n_components=1, whiten=True, batch_size=3); 6-row data
  count=[2,3,7,8,10,12], reading with NaN (also used by kernel_pca, fastica, factor_analysis, minibatch_nmf).
- mixed_kernel_pca (width 2): KernelPCA(n_components=2, kernel="rbf", gamma=0.025, eigen_solver="dense").
- mixed_fastica (width 2): FastICA(n_components=2, random_state=0).
- mixed_factor_analysis (width 1): FactorAnalysis(n_components=1, random_state=0).
- mixed_minibatch_nmf (width 2): MiniBatchNMF(n_components=2, init="random", batch_size=3, max_iter=20, tol=0.0,
  max_no_improvement=None, random_state=0).
- mixed_lda (width 2): LatentDirichletAllocation(n_components=2, learning_method="online", batch_size=3,
  max_iter=8, random_state=0) on non-negative counts.
- mixed_sparse_coder (width 3): SparseCoder(dictionary=[[1,0],[0,1],[0.5,-0.5]], transform_algorithm="threshold",
  transform_alpha=0.5).
All decomposition/kernel cases are labeled (pandas output) with extra cloned_transform.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- one-hot values, names and spans exact everywhere; numeric block atol=rtol=1e-12 by default (Float64
  reductions; fixed seeds and bounded inputs keep Fourier phases, Nystroem SVD and sketch FFT within it).
- mixed_minibatch_nmf 1e-9; mixed_lda 1e-7; mixed_sparse_coder 0.0 (inputs, median, dictionary and threshold are
  exactly representable).
- column_training_copy_* and column_supervised_metadata_* exact.

Native side: tests/compose/columns/<case>.mojo for every case above (mixed.mojo, mixed_numeric_categories.mojo,
mixed_raw_float_categories.mojo, mixed_raw_string_categories.mojo, mixed_categorical_impute.mojo,
mixed_numeric_impute.mojo, mixed_float_columns.mojo, mixed_integer_columns.mojo, column_terminal_output.mojo,
column_training_copy_float32.mojo, column_training_copy_float64.mojo, column_supervised_metadata_float32.mojo,
column_supervised_metadata_float64.mojo, mixed_boolean_columns.mojo, mixed_cluster_names.mojo,
mixed_feature_union.mojo, mixed_fourier.mojo, mixed_additive_chi2.mojo, mixed_kernel_maps.mojo, mixed_rbm.mojo,
mixed_truncated_svd.mojo, mixed_incremental_pca.mojo, mixed_kernel_pca.mojo, mixed_fastica.mojo,
mixed_factor_analysis.mojo, mixed_minibatch_nmf.mojo, mixed_lda.mojo, mixed_sparse_coder.mojo); routing cases use
tests/compose/support/column_copy_probe.mojo and tests/compose/support/column_routing_cases.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/columns/mixed_parity.py`.
"""
