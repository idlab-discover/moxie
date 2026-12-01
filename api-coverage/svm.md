# SVM API coverage

Tracking PR #16. Audited Moxie main at `79682fec` against local scikit-learn
1.10.dev0 at `4358542a1bd39af2e7e1cbace8b9fed067473c5b`. The reference
exports are in `sklearn/svm/__init__.py`, with estimator contracts in
`sklearn/svm/_classes.py` and `_base.py`, and the bound in
`sklearn/svm/_bounds.py`. All eight exports have native dense implementations.
The family implements the engines in
`families/svm/shared/libsvm/src/moxie/svm/_libsvm.mojo` and
`families/svm/shared/liblinear/src/moxie/svm/_liblinear.mojo`.

Paths in the tables are relative to [families/svm](../families/svm) unless
they start with `src/` or `notebooks/`, which are repository-relative.
Evidence entries identify existing tests. The validation section records
which checks ran during finalization.

| Public API | Coverage and Mojo behavior | Implementation and evidence |
| --- | --- | --- |
| `SVC` | Dense C-SVC, weighted fit and accuracy, ordered typed predictions, binary margins, multiclass OvO/OvR and optional tie-breaking. Platt calibration provides probabilities and log probabilities when enabled. | `algorithms/c_svm/src/moxie/svm/_c_svm.mojo`; `algorithms/c_svm/tests/test_kernel.mojo`, `tests/public_kernel_parity.py`. |
| `NuSVC` | Dense nu-SVC with the same inference surface, typed targets and fit options. Uses the pinned solver's nu feasibility rules and class-weight behavior. | `algorithms/nu_svm/src/moxie/svm/_nu_svm.mojo`; `tests/public_kernel_parity.py`, `tests/nu_svc_multiclass_parity.py`. |
| `SVR` | Dense epsilon-SVR with optional training weights, Float64 vector predictions and weighted R². Also exposes native decision values and owned fitted copies. | `algorithms/c_svm/src/moxie/svm/_c_svm.mojo`; `tests/public_kernel_parity.py`, `tests/kernel_regressor_copy_parity.py`, `tests/regressor_named_targets_parity.py`. |
| `NuSVR` | Dense nu-SVR with the same prediction, scoring, target and fitted-copy contracts. | `algorithms/nu_svm/src/moxie/svm/_nu_svm.mojo`; `tests/public_kernel_parity.py`, `tests/kernel_regressor_copy_parity.py`, `tests/regressor_named_targets_parity.py`. |
| `OneClassSVM` | Dense novelty fit ignores optional y. Supports weighted fit, fit_predict, Int64 predictions with values ±1, decision_function and score_samples. Offset is the negative of the fitted intercept. | `algorithms/one_class/src/moxie/svm/_one_class.mojo`; `tests/public_kernel_parity.py`, `tests/one_class_weight_routing_parity.py`. |
| `LinearSVC` | Dense hinge/squared-hinge, supported L1/L2 primal or dual settings, dual auto, OvR and Crammer–Singer. Weighted fit and accuracy, typed predictions and binary/multiclass margins. Sparse coefficient APIs are deferred with sparse storage. | `algorithms/linear/src/moxie/svm/_linear.mojo`; `algorithms/linear/tests/test_linear.mojo`, `algorithms/linear/tests/parity.py`, `tests/test_typed_array_targets.mojo`. |
| `LinearSVR` | Dense epsilon-insensitive or squared epsilon-insensitive fit with supported primal/dual settings and dual auto. Float64 vector predictions, weighted R² and a fitted copy. | `algorithms/linear/src/moxie/svm/_linear.mojo`; `algorithms/linear/tests/test_linear.mojo`, `algorithms/linear/tests/parity.py`, `tests/regressor_named_targets_parity.py`. |
| `l1_min_c` | Dense Float32/Float64 with native List targets, squared-hinge or log loss, optional intercept and scaling, and explicit ill-posed error. Partial array coverage. There is no NDArray y overload, and Float32 views go through a direct cast that can read nonlogical elements. Sparse input is deferred. | `algorithms/linear/src/moxie/svm/_bounds.mojo`; `algorithms/linear/tests/test_bounds.mojo`, `algorithms/linear/tests/bounds_driver.mojo`, `algorithms/linear/tests/parity.py`. |

| Shared public surface | Coverage and Mojo behavior | Implementation and evidence |
| --- | --- | --- |
| Constructors, `get_params`, `set_params`, clone and refit | Dense reference parameter names/defaults with typed records or named partial setters. Fit and setters return mutable borrows. Clone copies settings into an unfitted estimator. A raising fit preserves the previous model. `Dual`, `Gamma`, `Probability` and `ClassWeight` encode union-valued settings. Classifier seed `-1` selects native entropy. Native `fit_with_random_state` accepts a caller's stream where exposed. | Estimator modules above, `algorithms/c_svm/src/moxie/svm/_classification.mojo`; `tests/test_composition.mojo`, `tests/test_linear_fluent.mojo`, `algorithms/c_svm/tests/test_kernel_config.mojo`. |
| Targets and weights | All estimators accept dense Float32/Float64 X. Classifier generic targets and predictions are typed Lists, including string labels. Direct calls accept matching rank-one numeric/Boolean arrays and reject integers that would round in the default Float64 classifier. Regressor array targets convert to Float64. Column-vector targets require reshaping. Per-row weights are Float64. Classifiers reject a weight vector that removes an entire class, avoiding the pinned solver's original-label/compacted-model inconsistency. | `src/moxie/svm/_contracts.mojo` within the family; `tests/test_typed_array_targets.mojo`, `tests/classifier_array_targets_parity.py`, `tests/regressor_named_targets_parity.py`, `algorithms/c_svm/tests/test_kernel.mojo`. |
| Built-in, precomputed and native callable kernels | Linear, polynomial, RBF, sigmoid and precomputed, with scale/auto/numeric gamma. Native callables use `kernel="callable"` and explicitly pass a `KernelProvider` to fit and inference. Provider state belongs to the caller. Python callable objects require bindings. Rectangular precomputed inference uses one column per original training row. | `shared/libsvm/src/moxie/svm/_kernels.mojo`, `tests/public_kernel_parity.py`, `tests/callable_array_targets_parity.py`, `tests/svc_pairwise_search_parity.py`. |
| Kernel probabilities and learned attributes | Probability's typed default retains the pinned deprecation state. `has_predict_proba()` reports availability from configuration and unavailable probability inference raises a descriptive error. Classifier state includes `classes_`, `class_weight_`, `probA_` and `probB_`. Kernel state exposes `support_`, `support_vectors_`, `n_support_`, `dual_coef_`, `intercept_`, `n_iter_`, `fit_status_`, `shape_fit_` and `n_features_in_`. `shape_fit_` is a native Shape. `coef_()` is a method and requires a linear kernel. | Estimator wrappers and `_classification.mojo`; `algorithms/c_svm/tests/test_kernel.mojo`, `tests/public_kernel_parity.py`, `tests/kernel_threshold_parity.py`, `tests/fitted_feature_count_parity.py`. |
| Linear learned attributes | `coef_`, `intercept_`, `n_iter_`, `n_features_in_`, classifier `classes_`, and native diagnostic `fit_status_`. With intercept disabled the native field remains a rank-one zero array. | `algorithms/linear/src/moxie/svm/_linear.mojo`; `algorithms/linear/tests/test_linear.mojo`, `algorithms/linear/tests/parity.py`. |
| `feature_names_in_` and fitted width | Named arrays and numeric ColumnTables, including mixed column dtypes, learn and check schema order. Feature names are an optional List. `get_n_features_in()` is available on all seven estimators. Native callable kernels record input width but omit named-table inference, which would need an API combining schema and provider arguments. | `tests/test_kernel_named_tables.mojo`, `algorithms/linear/tests/test_linear.mojo`, `tests/fitted_feature_count_parity.py`; [kernel guide](../families/svm/algorithms/c_svm/docs/api.md#feature-names). |
| `set_fit_request`, `set_score_request`, `get_metadata_routing` | Native typed fit requests on all seven, score requests on supervised estimators. OneClassSVM has no score request. Typed alias forwarding is exercised by multioutput models and unsupervised Pipeline. Arbitrary Python metadata graphs depend on shared framework/binding support. | Estimator wrappers; `tests/test_metadata_composition.mojo`, `tests/metadata_composition_parity.py`, `tests/one_class_weight_routing_parity.py`. |
| Warnings, validation and verbosity | Native `fit_warnings` records convergence and probability deprecation where applicable. Mojo Error carries descriptive prefixes. Verbose output is a native summary. Python warning filters, exceptions, repr, reflection and rich display require bindings. | `tests/test_kernel_serialization.mojo`, `algorithms/linear/tests/test_linear.mojo`; [shared interfaces](../docs/interfaces.md). |
| Persistence | Experimental fitted/unfitted native model files for all seven estimators, including typed classifier labels. Callable archives store the training snapshot and require the provider again at inference. Python pickle requires a separate binding contract. | `src/moxie/svm/kernel_serialization.mojo` within the family, `algorithms/linear/src/moxie/svm/linear_serialization.mojo`; `tests/test_kernel_serialization.mojo`, `algorithms/linear/tests/test_serialization.mojo`, `tests/typed_array_targets_parity.py`. |
| Native exports | `SupportVectorClassifier`, `ProbabilisticSVC`, `SupportVectorRegressor` and `OneClassSupportVector` express capabilities. The package exports `SVCParams`, `NuSVCParams`, `SVRParams`, `NuSVRParams`, `OneClassSVMParams`, `ClassWeight`, `Dual`, `Gamma` and `Probability`. | `EXPORTS.json`, `src/moxie/svm/_base.mojo` within the family; `tests/test_contracts.mojo`, `tests/test_capabilities.mojo`. |

## Tracker disposition

| Part | Disposition and follow-up |
| --- | --- |
| 1. Multiclass, calibration and feature selection | Implemented through parent-owned adapters and typed label contracts. Use `BinaryAdapter` for OvR/OvO over SVC and NuSVC, `adapt_classifier` or `make_numeric_calibrator` for the supported label types, and `LinearSVCImportance` for coefficient selection. The univariate selector can use a List-target scorer. Evidence is in `tests/test_nu_svc_multiclass.mojo`, `tests/test_linear_composition.mojo`, `tests/test_typed_calibration.mojo` and `notebooks/svm/plot_svm_tie_breaking.ipynb`. Generic target stays a List. See remaining label and coefficient composition limits below. |
| 2. CV and grid search over Pipeline | Implemented for dense StandardScaler→SVC with the native typed adapters in `examples/model_selection_adapter.mojo`. Supports default five stratified folds, explicit or native splitter folds, selected registered scorer names, separate fit/score weights, and typed candidate mappings. Pairwise input uses its own adapter and slices both training axes. See `tests/test_composition.mojo`, `tests/svc_pairwise_search_parity.py`, and `notebooks/svm/plot_rbf_parameters.ipynb`. Dynamic Python search dictionaries and automatic adapter construction rely on shared model-selection APIs. |
| 3. Sparse matrices and coefficients | Deferred by the maintainer to the separate sparsity backlog. Dense estimators, `l1_min_c`, and coefficient state use dense storage and expose no CSR/CSC overloads or `LinearSVC.densify/sparsify`. Follow up in the sparse backlog with sparse fit/inference and coefficient storage contracts before exposing conversion methods. |
| 4. Persistence | Implemented for the seven SVMs through the two schema modules listed above. Fitted and unfitted archives, invalid states, typed labels, metadata, names and the callable snapshot have native contract coverage. Shared calibrator archives are a separate parent-owned surface. |
| 5. Documented adaptations | Retained typed parameters and targets, fluent borrows, Shape, explicit kernel provider, Float64 linear intercept array, independent native RNG and fit diagnostics. The earlier warning-printing report predates `fit_warnings`. |
| 6. Shared deferrals | Native names and typed sample-weight routing are implemented. Python binding/reflection and generalized routing remain shared work. Add equivalence tests for Python container metadata, request modes and warning translation when those owner APIs are available. |

## Known issues and follow-ups

- Extend `l1_min_c` with a rank-one NDArray label overload that preserves
  discrete labels, and route Float32 feature views through the existing
  stride-aware family conversion. Compare the public overloads against the
  pinned bound on contiguous and sliced arrays.
- Native numeric calibration and threshold wrappers depend on SVMs exposing
  `NumericClassifierClasses` for their exact label type. UInt64 predictions
  and standalone archives already preserve adjacent labels above Int64's
  range, but current adapters omit UInt64. Finish the SVM conformance and
  parent-owned support together, checking fitted/unfitted calibrator archives
  and weighted parity on adjacent large values.
- The coefficient selector uses an explicit LinearSVC adapter or a typed
  accessor for a kernel-linear model. Broader automatic coefficient discovery
  depends on a shared feature-selection contract. Cover kernel validity and
  fitted/unfitted feature importances when that contract is added.

## Delivery and PR disposition

The supplied open implementation PR list is empty. Tracking PR #16 is the
administrative closure candidate. No remote action was taken.

The interrupted `moxie-ticket-16` checkout at `19b19e5c` contains an
uncommitted UInt64 numeric-class capability change for SVC, NuSVC and
LinearSVC, parent adapter changes in `src/moxie/_calibration_adapter.mojo`
and `src/moxie/_classifier_targets.mojo`, plus calibrated archive and
large-label comparison fixtures in
`families/svm/tests/test_typed_calibration.mojo` and
`families/svm/tests/typed_calibration_parity.py`. Main contains the prior
Int32/Boolean calibration landing (`33b7cf03`) and typed standalone archives
(`22148f61`, `cb4c6757`). The UInt64 composition and round-trip work
remains outstanding because it crosses the family scope. Preserve the
worktree diff for a coordinated follow-up. Delivery 16-057 has an empty
result JSON.

## Validation

- The October family verification and the November 16-001 through 16-056
  delivery reports are historical evidence. In particular, the October
  family build, full SVM contracts, engine parity, independence check and
  three gallery notebooks were historical runs. The November reports describe
  individual integrations, and some numbered directories have no result.
- Finalization uses live source assembly, the existing locked Mojo 1.0.0
  environment and ignored private outputs. The scoped rerun results are
  recorded with the finalization changes.
