# Discriminant analysis API coverage

Audited Moxie main at `f32c0c34` against the clean local scikit-learn checkout at
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. The reference exports only LDA
and QDA in `sklearn/discriminant_analysis.py`. Inherited APIs come from
`sklearn/base.py`, `sklearn/linear_model/_base.py`,
`sklearn/utils/_set_output.py`, and `sklearn/utils/_metadata_requests.py`.
Both classifiers are usable for native dense classification. LDA also
provides supervised projection with SVD and eigen. See the [usage guide](../docs/discriminant_analysis/api.md).

## Public surface

In the table, [LDA](../src/moxie/_discriminant_analysis/_lda.mojo) and
[QDA](../src/moxie/_discriminant_analysis/_qda.mojo) link to their implementation
files. Test filenames are relative to [tests/discriminant_analysis](../tests/discriminant_analysis/).
“Adapted” indicates a supported native contract with a concrete API difference.
Each cited test identifies current source evidence. Execution status is recorded below.

| Public API | LDA | QDA | Source and test evidence |
| --- | --- | --- | --- |
| `LinearDiscriminantAnalysis`, `QuadraticDiscriminantAnalysis` | Implemented | Implemented | `src/moxie/discriminant_analysis.mojo` re-exports both. `test_public.mojo`, `contracts.mojo::test_trait_dispatch`. |
| `solver="svd"` | Implemented. `svd`, `lsqr`, `eigen`. Empirical LSQR uses a documented wider cutoff. | Implemented. `svd`, `eigen`. | `solve_svd`, `solve_lsqr`, `solve_eigen`, `svd_factor`, `eigen_factor`. `parity.py::main`, `lifecycle.mojo::test_defaults_match_sklearn`. |
| `shrinkage=None` | Adapted. Typed `Shrinkage` accepts absent, `"auto"`, and numeric [0,1] for LSQR/eigen. | Adapted. Same type, eigen only. | `_covariance.mojo::Shrinkage`, `estimate_covariance`. `contracts.mojo::test_shrinkage_representation`, `parity.py`. |
| `priors=None` | Adapted. Owned `Optional[List[Float64]]`. Estimates empirical priors when absent. Checks class count and negative values eagerly and normalizes totals outside the pinned tolerance. | Adapted. Same container and eager length check. Uses supplied values directly, as in pinned QDA. | LDA `resolve_priors`, QDA `_fit`. `contracts.mojo::test_priors_and_renormalization`, `parity.py`. |
| `n_components=None` | Implemented. Fitted limit is at most `min(p, k-1)`. | No reference API. | LDA `_fit`, `_transform`. `contracts.mojo::test_n_components_limits_transform`, `parity.py`. |
| `reg_param=0.0` | No reference API. | Implemented for SVD. Valid [0,1] values have no effect on eigen. | QDA `svd_factor`, `_validate_params`. `parity.py`. |
| `store_covariance=False` | Implemented. Retains SVD covariance when enabled. LSQR/eigen always retain it. | Implemented. Stores per-class covariance when enabled. | Both `_fit`. `parity.py`, `serialization.mojo`. |
| `tol=1e-4` | Implemented. Rank cutoff used by SVD. | Implemented. Rank check for either solver raises a contextual `LinAlgError` on rank deficiency. | Both `_validate_params`, LDA `solve_svd`, QDA `_fit`. `parity.py`. |
| `covariance_estimator=None` | Adapted. Statically typed `Optional[C]`, LSQR/eigen. Fits private configuration clones. | Adapted. Same type and ownership, eigen only. | `_covariance.mojo::{CovarianceEstimator,CovarianceEstimatorAdapter,estimate_covariance}`. `lifecycle.mojo::test_native_covariance_adapters_in_lda_and_qda`, `parity.py`, `compile_fail/covariance_without_trait.mojo`. Raw covariance-family estimators need the adapter because the family traits differ. |
| `fit(X, y)` | Adapted. Fluent mutable borrow. Failure resets learned state. | Adapted. Same. QDA's constructor is keyword-only. | Both `fit` and `_fit`. `contracts.mojo`, `lifecycle.mojo`, `array_targets.mojo`, `named_input_parity.py`. |
| `predict(X)` | Adapted. Returns owned `List[L]`. A binary tie selects the first class. A fitted single class returns that label for every row. | Adapted. Same container, argmax in class order. | Both `predict`. `contracts.mojo::test_shapes_binary_and_multiclass`, `test_string_labels_and_order`, `parity.py`. Single-class SVD prediction is exercised in `serialization.mojo::unfitted_and_zero_width`. |
| `decision_function(X)` | Implemented for matched native dtype. Rank one for one or two classes, otherwise a matrix of class scores. | Implemented for matched native dtype. Rank-one binary difference, otherwise joint log likelihoods. | Both `decision_function`. `contracts.mojo`, `parity_runner.mojo`, `parity.py`. |
| `predict_proba(X)` | Adapted. Same-dtype result, binary expit or multiclass softmax. Explicitly rejects a fitted single class where pinned softmax receives a rank-one input and errors. | Adapted. Same-dtype result via shifted log-softmax. Pinned NumPy may promote QDA values to Float64. | Both `predict_proba`, `_prediction.mojo`. `contracts.mojo`, `parity.py` (including posterior grids). |
| `predict_log_proba(X)` | Implemented for matched native dtype. Exact zeros use its smallest normal value. | Adapted. Stable log posteriors, same-dtype output. | Both `predict_log_proba`. `numerics.mojo::test_float32_log_probability_underflow`, `parity.py`. |
| `score(X, y, sample_weight=None)` | Adapted. Accuracy as Float64, with optional finite same-dtype native weights. | Adapted. Same. | Both `score`, `_prediction.mojo::accuracy`. `contracts.mojo` score tests. `composition.mojo` routed score tests. Signed weights with nonzero sum are accepted. |
| `transform(X)` | Adapted. SVD/eigen. Centering follows the fitted solver. Current LSQR or absence of fitted projection raises. | No reference API. | LDA `_check_transform_solver`, `_transform`. `lifecycle.mojo::test_transform_solver_lifecycle`, `composition.mojo`, `compile_fail/qda_transform.mojo`. |
| `fit_transform(X, y=None, **fit_params)` | Adapted. Requires y and returns a native array. No arbitrary Python keywords because fit takes no extra training metadata. | No reference API. | LDA training overloads. `contracts.mojo`, `array_targets.mojo`, `composition.mojo`. |
| `get_feature_names_out(input_features=None)` | Adapted. Owned component-name List. Validates explicit names and reports the fitted component limit, even if a rank-reduced table has fewer columns. | No reference API. | LDA `get_feature_names_out`. `composition.mojo`, `serialization.mojo::{named_lda,rank_reduced_projection}`. |
| `set_output(transform=None)` | Partial. Native `default` or `table` selects a variant via `transform_output` and `fit_transform_output`. Explicit `*_table` methods return typed tables. Pandas and Polars modes require Python container bindings. | No reference API. | LDA `set_output`, `_selected_output`. `serialization.mojo::configured_lda_output`, `composition.mojo`. |
| `get_params(deep=True)` | Adapted. Owned typed `LinearDiscriminantAnalysisParams`. | Adapted. Owned typed `QuadraticDiscriminantAnalysisParams`. | Both `get_params`. `lifecycle.mojo::test_set_params_typed_and_keyword`. Both values of `deep` yield the same typed record. Access nested configuration through its covariance object. |
| `set_params(**params)` | Adapted. Typed record or named updates. A nested Optional distinguishes clearing from omission. | Adapted. Same. | Both `set_params`. `lifecycle.mojo`, `composition.mojo::cloned_pipeline`. Rebuild a nested configuration through its typed API. |
| `clone`, `__sklearn_clone__` | Adapted. Unfitted clone preserves configuration, score request and output mode. | Adapted. Unfitted clone preserves configuration and score request. | Both clone hooks and `_covariance.mojo::clone_covariance_configuration`. `lifecycle.mojo`, `serialization.mojo`. Use `copy()` for an independent fitted value. Custom covariance types with learned state should override the default copy-based configuration clone. |
| `set_score_request`, `get_metadata_routing` | Partial. Typed score-weight request supports default name, alias, decline and unset. | Partial. Same. | Both request APIs and `src/moxie/metadata_routing.mojo`. `composition.mojo`, `serialization.mojo::test_score_request_lifecycle_and_archives`, `parity.py`. Arbitrary Python routing graphs need shared integration. No fit-weight request in the reference. |
| `classes_`, `get_classes()` | Adapted. Sorted typed List, owned snapshot through `ClassifierClasses`. | Adapted. Same. | Both `get_classes`, `_labels.mojo`. `contracts.mojo`, `array_targets.mojo`, `tests/pipeline/test_discriminant_classes.mojo`. The default Int labels expose numeric class selection to calibration. |
| `n_features_in_`, `get_n_features_in()` | Implemented, including shared trait getter. | Implemented, including shared trait getter. | Both `get_n_features_in`. `composition.mojo::{scaled_lda,lda_then_qda}`. |
| `feature_names_in_` | Adapted. Optional owned List for native numeric `ColumnTable`. Named inference checks schema order. | Adapted. Same. | Both `_fit_named`, `_work.mojo::check_named_input`. `serialization.mojo::{named_lda,named_qda}`, `named_input_parity.py`. Positional/named switches are silent. DataFrame integration requires a binding. |
| `means_`, `priors_` | Implemented as `(k,p)` and `(k,)` in estimator dtype. | Adapted. Same shapes. Dtype follows the estimator where NumPy can retain separate input/prior dtypes. | Both `_fit`. `parity_runner.mojo`, `parity.py`, `serialization.mojo`. |
| `coef_`, `intercept_` | Implemented. Binary `(1,p)` and `(1,)`. Multiclass `(k,p)` and `(k,)`. | No reference API. | LDA `_fit`. `parity_runner.mojo`, `parity.py`. |
| `covariance_` | Adapted. `Optional[NDArray]`, with availability determined at fit. | Adapted. Optional List of class matrices. | Both `_fit`. `parity_runner.mojo`, `serialization.mojo`. |
| `scalings_` | Adapted. Optional projection basis for SVD/eigen. | Adapted. List of per-class variance vectors. | Both `_fit`. `parity_runner.mojo`, `parity.py`. Degenerate subspaces cannot be compared vector by vector. |
| `explained_variance_ratio_`, `xbar_` | Adapted. Optional ratios for SVD/eigen and optional centroid for SVD. | No reference API. | LDA solvers and `_fit`. `parity_runner.mojo`, `serialization.mojo`. |
| `rotations_` | No reference API. | Adapted. List of class basis matrices with features along rows and directions along columns. | QDA factors and `_fit`. `parity_runner.mojo`, `parity.py`. |
| `__sklearn_is_fitted__`, validation | Adapted. Native state check, fixed learned fields, and Mojo errors with reference prefixes. | Adapted. Same. | Both `_state`, `_reset`, `__sklearn_is_fitted__`. `contracts.mojo::test_unfitted_errors`, `lifecycle.mojo`. |
| `__sklearn_tags__` | Partial. Native tags report 2-D input and a required single-output target. | Partial. Same. | Both `__sklearn_tags__`. `test_public.mojo::check_tags` exercises generic dispatch before and after each fit in both dtypes. Moxie's shared record represents a subset of sklearn tags. Array-API dispatch requires a compatible runtime backend. |
| `__getstate__`, `__setstate__`, persistence | Adapted. Native archive schema (latest 7) for fitted/unfitted state. | Adapted. Native archive schema (latest 5). | `src/moxie/discriminant_analysis_serialization.mojo`. `serialization.mojo`, `label_serialization.mojo`, `covariance_serialization.mojo`. Both require explicit codecs for nonstandard labels or covariance configuration. Python pickle requires bindings. |
| Warnings, rich display and reflection | Partial. Prior normalization emits an owned `FitWarning` record. Python process-wide warnings and HTML display require shared runtime integration. | Pinned QDA rank diagnostics are errors. Python rich display requires runtime integration. | `lifecycle.mojo::test_lda_fit_warnings_follow_successful_fits`, `serialization.mojo::lda_fit_warnings_round_trip`, `parity.py`. |
| Input and target containers | Partial. Dense Float32/64 NuMojo matrices or numeric native tables with ordered typed Lists or supported numeric target arrays. | Partial. Same. | Both fit/score overloads and `_labels.mojo`. `array_targets.mojo`, `named_input_parity.py`. Explicit conversion replaces Python array-like/mixed dtype coercion. Sparse fits are rejected by the reference too. Text feature columns need preprocessing. Non-CPU array namespaces require shared runtime support. |

### Native extension types

| Public API | Native contract and evidence |
| --- | --- |
| `DiscriminantClassifier`, `LinearDiscriminantTransformer` | `src/moxie/_discriminant_analysis_contracts.mojo` composes classifier, decision and log-probability traits, plus supervised projection for LDA. `contracts.mojo::test_trait_dispatch` and `compile_fail/missing_predict.mojo` check generic consumers. |
| `ClassLabel` | `_labels.mojo` defines the ordered, printable, copyable native domain. `test_public.mojo`, `array_targets.mojo` and `label_serialization.mojo` exercise typed targets and output ownership. |
| `LinearDiscriminantAnalysisParams`, `QuadraticDiscriminantAnalysisParams` | Owned records defined in LDA/QDA for typed configuration. `lifecycle.mojo::test_set_params_typed_and_keyword` covers the record and partial updates. |
| `Shrinkage`, `CovarianceEstimator`, `CovarianceEstimatorAdapter`, `NoCovarianceEstimator` | `_covariance.mojo` supplies the shrinkage value, native covariance fit/access contract, bridge from the covariance family and absent-estimator type. `contracts.mojo::test_shrinkage_representation`, `lifecycle.mojo`, `parity.py` and `compile_fail/covariance_without_trait.mojo` cover construction, fitting and invalid specializations. |
| `LinearDiscriminantAnalysisSchema`, `QuadraticDiscriminantAnalysisSchema`, `DiscriminantLabelCodec`, `DiscriminantCovarianceCodec` | `src/moxie/discriminant_analysis_serialization.mojo` supplies native schemas, version compatibility and caller-selected typed codecs. `serialization.mojo`, `label_serialization.mojo` and `covariance_serialization.mojo` cover fitted/unfitted state and failure paths. |

## Tracker #22 disposition

| Part | Disposition and current evidence |
| --- | --- |
| 1. Rank-deficient LSQR | Landed in `5d4e7abc`. `_lda.mojo::solve_lsqr` scales the cutoff by feature count for empirical covariance, including zero shrinkage. `parity.py::main` compares 200 queries each at widths 33, 49 and 73. The wider cutoff can discard a genuinely small direction near the reference threshold. Preserve this distinction until the numerical owner can demonstrate equivalent native rank decisions. |
| 2. Covariance interop | Landed in `a3d65d3b`. `_covariance.mojo::CovarianceEstimatorAdapter` bridges the trait boundary. `lifecycle.mojo` exercises both adapter dtypes and cloning. `parity.py` covers OAS, LedoitWolf, ShrunkCovariance and EmpiricalCovariance. The explicit wrapper remains the supported call. |
| 3. Scaled supervised projections | Landed in `847ec301` and later pipeline changes. StandardScaler implements the feature-count trait in `src/moxie/preprocessing/_scalers.mojo`. `src/moxie/_pipeline_api.mojo::make_pipeline` builds the pipeline. `src/moxie/_pipeline_sequential.mojo` implements dense, labeled and selected projections. `composition.mojo::{scaled_lda,scaled_lda_projection}` tests the combination. |
| 4. CV and search | Landed as typed composition in `d9bb3455`. `composition.mojo::cross_validation_and_search` uses `moxie.model_selection.DenseSupervisedAdapter` plus an explicit setter for the shrinkage grid and compares scores/refit through `parity.py::check_lda_search`. Python dictionary dispatch remains model-selection or binding work. |
| 5. Build blocker | Historical repair landed in `662c1dfe` and `4b4a29a9`. The root manifest still requires the locked Mojo 1.0 codec bundle. A worktree with no local Pixi environment needs the existing bundle mapped in a private manifest. Root precompile and whole-suite acceptance belong to shared tracker #20 and are outside this run. |
| 6. Solver changes before refit | Closed as a documented adaptation. `_lda.mojo::_transform` centers from the fitted solver. `5c6ba4a4` added `lifecycle.mojo::test_transform_solver_lifecycle` for both dtypes. Current LSQR rejects projection, and a model fitted with LSQR needs a projection-capable refit. |
| 7. Parity quality | Landed in `76569ce7`. `parity.py` uses Float64 `1e-10` and Float32 `5e-4` norm-wise tolerances, allowing input-precision and factorization differences. The 169-point multiclass QDA grid covers both solvers and dtypes. The runner aligns signs where directions are identifiable. |
| 8. Persistence and shared facilities | Native persistence, LDA warning records, native feature names and outputs, and typed score routing have shipped. Pipeline routes the documented score/fit, copy and grouped training cases. Family consumers live in `composition.mojo`, `training_metadata.mojo`, `grouped_training.mojo`, `grouped_column_training.mojo`, `grouped_column_copy_training.mojo`, `grouped_column_copy_output.mojo`, `column_output.mojo`, `mutable_output.mojo`, and `union_training_weights.mojo`. Keep Python containers, pickle, process-wide warning filters and metadata reflection with the shared owners. |

## Finalization changes

- Both classifiers expose the shared dense, required single-output tags.
  `tests/discriminant_analysis/test_public.mojo` checks the generic public query
  for fitted and unfitted estimators in both feature dtypes.
- Fit and score validate native Float32/Float64 label Lists with the same
  finite, whole-number and signed 64-bit checks as numeric target arrays.
  `tests/discriminant_analysis/array_targets.mojo::check_floating` covers valid
  labels, both feature and target dtypes, positional and named calls,
  projection, score rejection and failed-refit state. The independent pinned
  comparison in `named_input_parity.py::_check_float_target_validation` checks
  List/array input in fit and score with pinned target and accuracy helpers.
  Native errors share the family wording across both containers.
- `composition.mojo` and `composition_float32.mojo` use one driver per
  feature dtype. The combined driver exhausted the 8 GiB compiler cap in
  this run. Both split drivers use the same test body, and `parity.py` combines
  their output before comparison.

## Remaining issues and follow-ups

- Pinned single-class LDA can raise `IndexError` on a positive LSQR/eigen
  score and `AxisError` on either probability method. A direct pinned probe
  confirmed both cases. Native prediction uses the sole class, and both
  probability methods raise a descriptive `ValueError`. Keep the native
  behavior explicit and add standalone single-class LSQR/eigen contract cases
  if extending degenerate-fit coverage. The main parity corpus focuses on
  LDA with two or more classes.
- Float32 uses Float64 work arrays and rounds fitted/output arrays to the estimator
  dtype. The pinned NumPy path can retain or promote an intermediate differently.
  When adding mixed-dtype/native array coercion, compare each learned array and
  output separately. Existing Float32 log-probability parity compares exponentiated
  results to account for cancellation and clamping in pinned sklearn.
- Beyond the matched dense fixtures, Python array-like coercion, Array API dispatch,
  Python warning filters, arbitrary metadata graphs, native-to-Python output
  containers and pickle require shared runtime/binding support and dedicated tests.
  Native codec tests cover caller-defined configuration and labels. Test additional
  codecs and versions as those formats are introduced.

## Delivery and PR disposition

The supplied open implementation PR list is empty. Tracking PR #22 is the
administrative closure candidate. `../moxie-ticket-22` is clean at
`1c2f2c32`, an ancestor of audited main with an empty family-path diff. Its last
change routes groups, weights and copy flags to labeled/runtime LDA outputs,
covered in `tests/discriminant_analysis/grouped_column_copy_output.mojo` and
`parity.py::check_grouped_column_training`. The older handoff worktree’s
`a0d49d41` is already recorded by `faeb8093` and has the same stable patch ID
as the landed `5d4e7abc`. No unique pending changes were found in either
worktree. Every commit named in the November delivery JSON summaries is an
ancestor of audited main, including `1c2f2c32`.

## Validation

- Assembled live sources with `shared/assembly/tools/assemble_family.py` and
  reused `../moxie/.pixi/envs/default` (Mojo 1.0.0, MAX 26.5.0). The private
  manifest supplied the same locked `mojo_snappy.mojoc` bundle to assembly.
  The isolated consumer used a temporary copy of that bundle at the original
  manifest's ignored path. No toolchain or source revisions changed.
- Compiled all 18 family contract drivers, the estimator parity driver and the
  example with `mojo build -O3 --fp-mode=contract=off -I builds/deps -I tests/discriminant_analysis -I tests/compose/support`
  and the repository's 8 GiB per-process compiler limit. Invoke
  `python tools/discriminant_analysis_checks.py test-only` and
  `python tools/discriminant_analysis_checks.py parity-only` with these binaries.
- Verified the pinned oracle revision and clean source checkout. The family
  oracle loads pinned Python/Cython bodies. The locked sklearn 1.9.1 wheel
  supplies infrastructure. Comparisons used `OMP_NUM_THREADS=1` and
  `OPENBLAS_NUM_THREADS=1`.
- `test-only` passed all family drivers, including 36 named contract,
  lifecycle and numerics tests, both composition precisions, archive
  round trips, the example, ownership checks, four compile-fail probes
  and a fresh isolated consumer.
- `parity-only` passed 644 estimator cases with zero failures, including
  60 expected errors and 12 rank-deficient LSQR cases. It also passed the
  pipeline projection, metadata and CV/search comparisons, named input
  and labeled/selected output checks, 22 numeric target comparisons,
  and the pinned floating List/array validation.
- The October 604-case report, November per-delivery results and the three
  notebooks under `notebooks/discriminant_analysis/` are historical evidence.
  Repository-wide precompile/suites and notebook execution were outside
  the scoped run.
