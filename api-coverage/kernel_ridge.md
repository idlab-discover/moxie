# KernelRidge API coverage

[Tracking PR #17](https://github.com/idlab-discover/moxie/pull/17) covers
`sklearn.kernel_ridge.KernelRidge`, the module's public estimator. The reference
is the clean local scikit-learn checkout at
`4358542a1bd39af2e7e1cbace8b9fed067473c5b` (1.10.dev0), especially
`sklearn/kernel_ridge.py`, `sklearn/base.py`,
`sklearn/metrics/pairwise.py`, `sklearn/linear_model/_ridge.py`, and
`sklearn/tests/test_kernel_ridge.py`. The current-source audit starts at
Moxie `657921d5`. The [family guide](../families/kernel_ridge/docs/family.md)
documents native calls and numerical tolerances.

## Public API

Paths in the table are relative to the repository root. "Adapted" means the
native contract differs from Python. The validation section identifies which
evidence was rerun for this audit.

| Public API or capability | Coverage and Mojo behavior | Implementation and evidence |
| --- | --- | --- |
| `KernelRidge(alpha=1, *, kernel="linear", gamma=None, degree=3, coef0=1, kernel_params=None)` | Implemented for dense data. `KernelRidge[dtype, Metric]` supports Float32 or Float64 trait-associated input and target types, with Float64 as the default. Direct calls infer dtypes independently. `Metric` statically selects the native callable type. | `src/moxie/kernel_ridge.mojo`, `src/moxie/_kernel_ridge/_estimator.mojo` (constructors); `families/kernel_ridge/tests/test_contracts.mojo`, `test_capabilities.mojo` and `test_dtypes.mojo` in the same directory. |
| `alpha` | Adapted. `ScalarOrVector` holds a Float64 or `List[Float64]`; accepts a scalar, a length-one broadcast value or one finite nonnegative value per target. Native validation rejects malformed lengths and negative/nonfinite list items. The reference's private solver can silently ignore surplus values or leave columns unwritten for short unequal penalties. | `src/moxie/_kernel_ridge/_estimator.mojo` (`_fit`), `_promotion.mojo` in the same directory; `families/kernel_ridge/tests/test_dtypes.mojo`, `check_dtype_parity.py`. |
| `kernel` strings | Implemented for dense linear, poly/polynomial, rbf, laplacian, sigmoid, cosine, additive_chi2, chi2 and precomputed. Precomputed fit requires `(n, n)`; prediction requires `(m, n)`. | `src/moxie/_kernel_ridge/_kernels.mojo`, `_estimator.mojo` (`_get_kernel`); `families/kernel_ridge/tests/test_kernel_ridge.mojo`, `check_parity.py`, `check_dense64_parity.py`. |
| `gamma` | Implemented. Default is kernel-dependent, generally `1 / n_features` when used. The pinned estimator forwards None to chi2, which requires an explicit gamma here. | `src/moxie/_kernel_ridge/_kernels.mojo`, `_estimator.mojo`; `families/kernel_ridge/tests/test_kernel_ridge.mojo`, `check_parity.py`. |
| `degree`, `coef0` | Implemented. Float64 defaults are 3 and 1. Fit validates their ranges even when the kernel ignores them; prediction uses only active kernel parameters. | `src/moxie/_kernel_ridge/_estimator.mojo` (`_validate_params`), `_kernels.mojo`; `families/kernel_ridge/tests/test_kernel_ridge.mojo` (`prediction_params`), `check_parity.py`. |
| Callable `kernel` and `kernel_params` | Adapted. `RowKernel` borrows typed rows and `MatrixKernel` returns the complete kernel matrix. `KernelParameters` holds Float64, Int, Bool and String values; other state belongs in the callable struct. Python functions and arbitrary kwargs objects require bindings. Named kernels ignore the map. | `src/moxie/_kernel_ridge/_kernels.mojo`, `_api.mojo`, `_estimator.mojo`; `families/kernel_ridge/tests/test_api.mojo`, `test_kernel_ridge.mojo`, `check_parity.py`. |
| GP kernel objects as `kernel` | Adapted. Use `GaussianProcessKernel` for built-in leaves or composed `Kernel`, or `TypedGaussianProcessKernel[K]` for a Float64 GP `KernelContract`. The GP matrix contract uses Float64, including where sklearn's DotProduct can keep Float32. A dtype-aware GP evaluation path needs pinned coefficient and prediction dtype tests for Float32 DotProduct and compositions before that gap can close. | `src/moxie/_kernel_ridge/_gp_kernel.mojo`; `families/kernel_ridge/tests/check_gp_kernel_parity.py`, `gp_kernel_parity_runner.mojo`; `tests/gaussian_process/regression/vector_kernel.mojo`, `vector_kernel_parity.py` in the same directory; `notebooks/kernel_ridge/plot_compare_gpr_krr.ipynb`. |
| `fit(X, y, sample_weight=None)` | Adapted. Mutates and returns a mutable borrow. Finite, nonempty dense X and vector or column/multi-target y. A successful fit replaces learned state; a failed validation or solve preserves it. Uses Cholesky with least-squares fallback for a shared alpha. Fit weights are finite nonnegative Float64 scalars or lists. Native all-zero lists follow the scalar-zero solution; the reference rejects all-zero arrays. The implementation has no distinct Float32 weight arrays. | `src/moxie/_kernel_ridge/_estimator.mojo` (fit, `_weights`), `_promotion.mojo`, `_solve.mojo`; `families/kernel_ridge/tests/test_kernel_ridge.mojo`, `test_fluent.mojo`, `check_parity.py`, `check_dtype_parity.py`, `check_numerics_parity.py`. |
| `predict(X)` | Adapted. Returns `FloatingArray` (Float32/Float64 NDArray arms); target rank and row order are preserved. Reads current kernel parameters and existing coefficients. | `src/moxie/_kernel_ridge/_estimator.mojo` (`_predict`), `_promotion.mojo` (`prediction_product`); `families/kernel_ridge/tests/test_kernel_ridge.mojo`, `check_parity.py`, `check_dtype_parity.py`. |
| `score(X, y, sample_weight=None)` | Adapted. Uniform-average R² with Float64 accumulation. Supports scalar/list weights, including signed score weights with nonzero total. Singleton returns NaN after validation. | `src/moxie/_kernel_ridge/_estimator.mojo` (`_score_prediction`); `families/kernel_ridge/tests/test_kernel_ridge.mojo` (`singleton_score_weights`), `check_parity.py` and `score_parity_runner.mojo`. |
| `get_params(deep=True)`, `set_params(**params)` | Adapted. Owned typed map, field-based record and named fluent updates. Optional gamma, callable and parameter map have explicit reset support. Nested string keys and Python reflection are unavailable; update typed callable values through a search adapter. If both kernel keys are present, the explicit `native_kernel` update takes precedence, independent of map order. | `src/moxie/_kernel_ridge/_estimator.mojo` (parameter methods), `_api.mojo` (`ParameterUpdate`); `families/kernel_ridge/tests/test_api.mojo`, `test_fluent.mojo`, `test_composition.mojo`. |
| `clone`, `__sklearn_clone__` | Implemented as a configuration-only copy, including metadata requests. Native `copy()` retains independent learned state. | `src/moxie/_kernel_ridge/_estimator.mojo`; `families/kernel_ridge/tests/test_kernel_ridge.mojo`, `test_api.mojo`, `test_composition.mojo`. |
| Fitted state and `check_is_fitted` | Adapted. Native `__sklearn_is_fitted__` reports a flag; inference raises Mojo `Error` with `NotFittedError` prefix. Other validation uses descriptive Mojo errors. | `src/moxie/_kernel_ridge/_estimator.mojo`, `src/moxie/utils/validation.mojo`; `families/kernel_ridge/tests/test_kernel_ridge.mojo`, `test_api.mojo`. |
| `dual_coef_` | Adapted. `FloatingArray` retaining vector, column or multiple-target rank and independent solver-selected dtype. | `src/moxie/_kernel_ridge/_estimator.mojo`, `_promotion.mojo`; `families/kernel_ridge/tests/test_dtypes.mojo`, `check_dtype_parity.py`. |
| `X_fit_` | Adapted. Owned `FittedArray` snapshot with Float32, Float64, Int32 or Int64 NDArray arms; accepts valid strided inputs. Python array-like coercions and other dtype widths have no native overloads. | `src/moxie/_kernel_ridge/_estimator.mojo` (`_fit`), `_promotion.mojo`; `families/kernel_ridge/tests/test_kernel_ridge.mojo`, `test_dtypes.mojo`, `check_dtype_parity.py`. |
| `n_features_in_` | Implemented after fit. In precomputed mode it is the training sample count. | `src/moxie/_kernel_ridge/_estimator.mojo`; `families/kernel_ridge/tests/test_kernel_ridge.mojo`, `test_composition.mojo`. |
| `feature_names_in_` and name validation | Adapted. Explicit `feature_names=` list on fit/predict/score substitutes for dataframe inference. Names are independently owned, match in order if present on both sides, and clear after unnamed refit. One-sided names are accepted without a warning. A dataframe binding and a diagnostic path are needed for Python-equivalent behavior. | `src/moxie/_kernel_ridge/_estimator.mojo` (`_check_names`, fit overloads); `families/kernel_ridge/tests/test_api.mojo`, `check_api_reference.py`. |
| `get_metadata_routing()`, `set_fit_request`, `set_score_request` | Partial. Native owned `KernelRidgeMetadataRequest` with independently configurable fit/score aliases, decline and unset; parents can call `route`. The family returns its own record, so it lacks the shared `FitScoreMetadataRequestProvider` integration. A compatibility-preserving request adapter must keep the public snapshot and persistence format readable. Verify distinct fit/score aliases through a parent such as Pipeline. | `src/moxie/_kernel_ridge/_api.mojo`, `_estimator.mojo`; `families/kernel_ridge/tests/test_api.mojo`, `check_api_reference.py`, `test_serialization.mojo`. |
| Estimator tags and pairwise CV | Partial. `PairwiseInput` reports the current configuration; CV adapters select training columns using the shared two-axis selector. `get_tags` exposes two-dimensional input and required single/multi-output targets. Use the independent pairwise query because the shared tag record has no sparse or pairwise fields. | `src/moxie/_kernel_ridge/_estimator.mojo` (`pairwise_input`), `src/moxie/_multiclass_contracts.mojo`, `src/moxie/base.mojo` (native tags); `families/kernel_ridge/tests/test_composition.mojo`, `check_pipeline_search_parity.py`, `test_kernel_ridge.mojo`, `check_api_reference.py`. |
| CSR/CSC fit and predict | Deferred. The estimator signatures and fitted variants accept dense NDArrays only. The maintainer moved sparse support to the separate sparsity backlog. | [Sparse acceptance plan](../families/kernel_ridge/docs/api-surface.md#deferred-sparse-feature-inputs); pinned `sklearn/tests/test_kernel_ridge.py::test_kernel_ridge_sparse`. |
| Warnings | Partial. Least-squares fallback records sklearn's `UserWarning` category and message in `fit_warnings`. Successful fits replace the records; failures preserve them. Clones and loaded models start with an empty list. Singleton score and one-sided feature names still lack diagnostics because fit records only describe fit. Extend the native direct-call diagnostic path with pinned warning cases for those methods. | `src/moxie/_kernel_ridge/_promotion.mojo`, `_estimator.mojo`; `families/kernel_ridge/tests/test_kernel_ridge.mojo` and `check_api_reference.py` check warning content and the native test checks lifecycle. |
| Python state hooks and display | Unsupported. The native estimator has no Python object/binding to participate in pickling, dynamic reflection or rich display. Native persistence is available below. | [Shared estimator contract](../docs/interfaces.md#explicit-mojo-differences). |

## Native extensions

| Export or capability | Contract and evidence |
| --- | --- |
| `KernelRidgeRegressor`, `KernelRidgeParams`, `get_params_record()` | Native regression trait and typed configuration snapshot in `src/moxie/_kernel_ridge/_estimator.mojo`. Generic conformance and direct configuration are exercised by `families/kernel_ridge/tests/test_family.mojo`, `test_api.mojo` and `test_fluent.mojo`. |
| `ScalarOrVector`, `FloatingArray`, `FittedArray` | Public variants in `src/moxie/_kernel_ridge/_estimator.mojo` and `_promotion.mojo`. See the fit, prediction and dtype rows above. |
| `RowKernel`, `MatrixKernel`, `GaussianProcessKernel`, `TypedGaussianProcessKernel`, `KernelParameters`, `KernelParameterValue` | Native callable extension points re-exported by `src/moxie/kernel_ridge.mojo`. See the callable and GP rows above. |
| `WeightRequest`, `KernelRidgeMethodRequest`, `KernelRidgeMetadataRequest` | Family-owned native request types in `src/moxie/_kernel_ridge/_api.mojo`. The routing row above records the shared-provider gap. |
| `KernelRidgeSchema`, `NativeKernelAdapter` | Experimental native persistence with shared `save_model`/`load_model`, current schema v3 and readers for v1/v2. Callable persistence requires a user-selected adapter for the exact kernel type. No default GP-kernel serializer is supplied. Implement and verify a GP state adapter before claiming GP persistence. `src/moxie/kernel_ridge_serialization.mojo`; `families/kernel_ridge/tests/test_serialization.mojo`, `tests/fixtures/schema-v1/`, and `examples/callable_kernel.mojo` under that family. |

## Tracker disposition

Parts 2–4 have implementations for the tracked dense use cases. Part 5
documents native adaptations. Part 1 remains deferred to the sparsity backlog.
The tracker can close with the follow-ups recorded below.

| Part | Disposition and follow-up |
| --- | --- |
| 1. CSR/CSC | Maintainer-deferred. Carry forward the separate sparsity backlog (`../moxie-sparsity/sources/pr-17.md` in the maintainer workspace). When reopened, define fitted sparse snapshots and compare CSR/CSC fit and mixed dense/sparse prediction against the pinned tests using the family acceptance plan. |
| 2. GP kernels and nested tuning | Dense objective implemented by `a5342ca7` and `145eb817`, extended by `231bb70e` for custom typed GP kernels. The periodic notebook passes complete alpha/length-scale/periodicity records to native `GridSearchCV` in sklearn's sampled order and refits the winner. It uses sklearn to draw candidates and a typed adapter to configure them. A literal `kernel__*` string interface would require a shared nested-routing contract. GP Float32 arithmetic remains a documented limitation. |
| 3. Scaled Pipeline search and scoring | Implemented by `9b6520b6` and `d485d92f`. `families/kernel_ridge/tests/test_composition.mojo` covers the StandardScaler Pipeline, typed final-step updates and default R² through `EstimatorScore`; `check_pipeline_search_parity.py` compares the refit and folds. The regression notebook uses shared `NegMeanSquaredError` from `moxie.model_selection._evaluation`, with focused tests in `families/model_selection/algorithms/validation/tests/neg_mean_squared_error.mojo` and `neg_mean_squared_error_parity.py`. Typed adapters and scorers remain the native API. |
| 4. Pairwise/sparse tags | Precomputed CV behavior implemented in `c82af6a8` (merged through `e0ddef3`). `check_precomputed_cv` in `families/kernel_ridge/tests/test_composition.mojo` uses `pairwise_input` and `select_rows(X, rows, columns=train)`; the pinned Python comparison checks five folds. KernelRidge also reports native rank and target tags. A generic sklearn tag dictionary remains outside the native contract. Sparsity follows part 1. |
| 5. Documented adaptations | Informational. Keep strict alpha validation, typed dtype variants and callbacks, explicit feature names, fluent borrows and Mojo errors. The family contract and table above describe the accepted inputs and tests. |

### Implementation PRs and interrupted work

The supplied open implementation PR list is empty. The commits cited above are
in current main history. The read-only `moxie-ticket-17` checkout was clean
at `e34c6cfa`, an ancestor of current main, with no unique commits or tracked
family changes. It contained ignored build and oracle artifacts, but no changes
to integrate. The original November delivery reports and the October verification
map describe earlier states and do not supersede current source or test results.

## Known issues and follow-ups

- **Composition scope.** Bare/pairwise CV and scaled search have dedicated
  evidence. KernelRidge-specific `TransformedTargetRegressor` and
  `MultiOutputRegressor` parity was not exercised. If needed, add targeted
  composition cases using the owners' adapters and compare refit/predict/score
  against pinned sklearn, including shape boundaries.
- **GP, metadata and diagnostics.** The corresponding API rows describe the
  remaining dtype, parent-routing and warning gaps and their acceptance cases.

## Validation

Rerun on `657921d5` using the existing locked Mojo 1.0.0 environment
(`ed45d567`) and live assembly from the root `DEPENDENCIES.json`. The
family used private `builds/` outputs and the existing Snappy compiler asset
required by that manifest. The prior pinned oracle wheel was unpacked into
the private build directory. Its estimator, base, pairwise, ridge solver and
GP kernel Python files matched the clean reference checkout byte for byte.
The scorers' source-extraction harness uses its required 1.9.1 support wheel
and loads the pinned scorer, dummy estimator and regression metric sources.

| Command or entry point | Result |
| --- | --- |
| `families/kernel_ridge/tools/check.py test-only` after `assemble()` | Passed live-source ownership, native contracts, capability conformance, numerics, dtypes, serialization, API, fluent calls, composition and four expected compile failures. |
| `families/kernel_ridge/tools/check.py parity-only` | Passed feature-name and metadata probes, 468 dense estimator cases, 720 score cases, 24 GP cases, 20,288 dtype cases, 344 numerical-helper cases and 520 dense Float64 cases. The GP compile emitted an existing recursion warning in `src/moxie/gaussian_process/kernels.mojo` (`_append_subtree`); the tested compositions passed. |
| `families/kernel_ridge/tests/check_pipeline_search_parity.py` | Passed candidate order, 30 pipeline fold scores, means, ranks, winning index, 40 refit predictions and five precomputed CV fold scores. |
| `families/model_selection/algorithms/validation/tests/neg_mean_squared_error.mojo` and `neg_mean_squared_error_parity.py` | Passed 24 pinned scorer cases across negative MSE, MAE and RMSE, plus native error contracts. |
| `families/model_selection/algorithms/splitters/tests/select_rows.mojo` | Passed the two-axis selection contract using current family assembly. |

After the API fixes, the same family contracts, family parity and pipeline/CV
comparison passed again. New cases cover both insertion orders and explicit
reset of the kernel keys, the shared rank and target tags, and warning
content, copies, clone, reload, failed fit and refit. Both family examples
compiled and ran. The scoped custom GP test
`tests/gaussian_process/regression/vector_kernel_parity.py` passed 37
comparisons, including the typed and composed KernelRidge adapter paths.

Historical evidence only. November deliveries validated all 100 learning-curve
scores in `notebooks/kernel_ridge/plot_kernel_ridge_regression.ipynb` and
2,500 periodic search fold scores, 500 ranks and 1,000 refit predictions in
`notebooks/kernel_ridge/plot_compare_gpr_krr.ipynb`. This audit used focused
correctness entry points. Both gallery notebooks include timing cells and were
outside the rerun.
