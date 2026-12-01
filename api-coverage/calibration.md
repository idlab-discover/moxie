# Calibration API coverage

Tracking PR #11. Audited Moxie main at `dd4cab5b` against local scikit-learn
1.10.dev0 at `4358542a1bd39af2e7e1cbace8b9fed067473c5b`. The reference
surface is `sklearn/calibration.py`, with inherited contracts in
`sklearn/base.py` and plotting validation in `sklearn/utils/_plotting.py`.
Paths below refer to the current Moxie tree. A listed test indicates available
coverage. See Validation for the checks rerun during finalization.

| Public API or member | Coverage and Mojo behavior | Implementation and evidence |
| --- | --- | --- |
| `CalibratedClassifierCV(estimator=None, *, method="sigmoid", cv=None, n_jobs=None, ensemble="auto")` | Adapted. Both omission and explicit `None` select adapted native `LinearSVC(random_state=0)`. The typed parameter exposes the default adapter immediately. Other bases opt in through an adapter or a native-label wrapper. | `src/moxie/calibration.mojo`, `src/moxie/_calibration_cv.mojo` (constructors), `tests/calibration/test_default_fit_routing.mojo`, `tests/calibration/check_parity.py`. |
| `method`, `ensemble` | Adapted. Sigmoid uses Newton/backtracking, isotonic uses the shared native regressor, and temperature uses golden-section search. Fit averages fitted folds or pools out-of-fold responses and fits the base on all rows. Auto pools a frozen base. Temperature encodes labels internally and rejects ensemble folds missing training classes because it uses one jointly normalized class response. Invalid response shapes and probabilities raise. | `src/moxie/_calibration_cv.mojo` (`response`, `_CalibratedClassifier`, `_fit_using`), `src/moxie/_calibration_algorithms.mojo`, `tests/calibration/test_calibration.mojo`, `tests/calibration/test_isotonic_reuse.mojo`, `tests/calibration/check_parity.py`. |
| `cv` | Partial. None, integers, typed KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold and materialized `List[CalibrationSplit]` work. LeaveOneOut raises as in sklearn. Shuffled native splitters require an integer seed. Other splitter classes and iterable split sources must be materialized because the variant has a fixed set of types. Pooled test splits must partition the samples. | `src/moxie/_calibration_splits.mojo`, `tests/calibration/test_splits.mojo`, `tests/calibration/test_grouped_cv.mojo`, `tests/calibration/check_grouped_cv.py`, `tests/calibration/check_parity.py`. |
| `n_jobs` | Adapted. None and 1 are serial, positive and negative values select native CPU workers using fold-count caps, zero raises. No Python joblib backend. | `src/moxie/_calibration_cv.mojo` (`_fit_using`), `tests/calibration/test_calibration.mojo`, `tests/calibration/check_parity.py`. |
| `fit(X, y, sample_weight=None, **fit_params)` | Partial. Fluent mutable borrow, with dense Float64/Float32 or numeric named tables and explicit weights. Weights must be finite and nonnegative with positive sum. Direct weights sent to an unweighted base raise under the adapter contract. Use typed weight routing for calibration-only weights. Ordinary fit replaces learned state, and failed fit preserves the last successful state. `CalibrationFitParams` records explicitly slice per-row fields and forward to base clones. Arbitrary Python keyword dictionaries and data containers have no binding. | `src/moxie/_calibration_cv.mojo` (fit overloads, `_fit_using`), `src/moxie/_calibration_estimator.mojo` (`_fit_target`), `tests/calibration/test_fit_params.mojo`, `tests/calibration/check_fit_params.py`, `tests/calibration/test_typed_tables.mojo`, `tests/calibration/check_typed_tables.py`, `tests/calibration/test_public.mojo`. |
| `predict_proba(X)`, `predict(X)`, `score(X, y, sample_weight=None)` | Adapted. Owned Float64 probabilities in class order, first-class tie break and accuracy with optional weights. Typed wrappers return native labels. Concrete Float32 features can be widened to the Float64 calibration boundary. Generic trait types remain static. Inference raises before successful fit. | `src/moxie/_calibration_cv.mojo` (inference and scoring), `tests/calibration/test_contracts.mojo`, `tests/calibration/test_typed_labels.mojo`, `tests/calibration/check_parity.py`. |
| `classes_`, `n_features_in_`, `feature_names_in_` | Adapted. Core exposes ordered classes, input width, and optional table names. Native-label wrappers expose owned typed classes and a names accessor. Names come from calibration input, including with frozen bases. Tables must match learned name order and unnamed arrays are accepted positionally without a warning. sklearn takes attributes from the fitted base where available. | `src/moxie/_calibration_cv.mojo` (learned fields and table overloads), `tests/calibration/test_calibration.mojo`, `tests/calibration/test_typed_tables.mojo`, `tests/calibration/check_typed_tables.py`. |
| `calibrated_classifiers_` | Adapted. The core exposes a list of native pairs with base estimator, class order, method and fitted calibrators. Sigmoid coefficients, isotonic thresholds and temperature beta are held in typed records. Native-label wrappers retain encoded fitted pairs in their core model and expose decoded classes and predictions. | `src/moxie/_calibration_cv.mojo` (`_CalibratedClassifier` and wrapper storage), `src/moxie/_calibration_algorithms.mojo`, `tests/calibration/test_calibration.mojo`, `tests/calibration/test_serialization.mojo`. |
| `get_params(deep=True)`, `set_params(**params)` | Adapted. The owned record keeps a typed base estimator. Nested params are reached through the base record. Core keyword updates are available, and the full record supports resets and the native-label wrappers. Python's flattened nested keys would require a dynamic parameter binding. | `src/moxie/_calibration_cv.mojo` (`CalibratedClassifierParams`, parameter methods), `tests/calibration/test_calibration.mojo`, `tests/calibration/test_composition.mojo`. |
| `clone`, fitted-state hooks | Adapted. Configuration clone is unfitted. A frozen child survives cloning as a fitted snapshot. Fixed fields exist before fit and native fitted-state checks guard inference. | `src/moxie/_calibration_cv.mojo` (`__sklearn_clone__`, `__sklearn_is_fitted__`), `src/moxie/_calibration_frozen.mojo`, `tests/calibration/test_composition.mojo`, `tests/calibration/test_public.mojo`. |
| `get_metadata_routing`, `set_fit_request`, `set_score_request` | Partial. Native fit and score request records support direct, aliased, declined and unset weight requests, with a separate group route. Pipeline and model-selection adapters implement named consumers. Python's graph and general metadata require shared discovery and forwarding across parents. | `src/moxie/_calibration_cv.mojo`, `src/moxie/_calibration_model_selection.mojo`, `tests/calibration/test_composition.mojo`, `tests/calibration/test_cv_routing.mojo`, `tests/calibration/test_cv_multimetric_routing.mojo`, `tests/calibration/test_permutation_routing.mojo`, `tests/calibration/test_grouped_native_model_selection.mojo`. |
| `__sklearn_tags__` | Partial. Native tags expose the two-dimensional feature contract and skip-test flag. Sparse and Array API flags are unavailable because neither capability is in the calibration input contract. | `src/moxie/_calibration_cv.mojo`, `tests/calibration/test_tags.mojo`, `tests/calibration/check_tags.py`. |
| `calibration_curve(y_true, y_prob, *, pos_label=None, n_bins=5, strategy="uniform")` | Partial. Uniform and quantile bins, explicit count or `"cube_root"`, inferred standard positive class, explicit numeric or string positive class, and occupied-bin Float64 results. Numeric targets and probabilities accept Float32/Float64 vectors and single columns, including views. String labels use `List[String]`. Exact integer domains need typed label overloads, and Python array-like conversion needs a binding. Native validation requires finite inputs. | `src/moxie/_calibration_curve.mojo`, `tests/calibration/test_curve_types.mojo`, `tests/calibration/test_calibration.mojo`, `tests/calibration/check_parity.py`. |
| `CalibrationDisplay(prob_true, prob_pred, y_prob, *, estimator_name=None, pos_label=None)` and input attributes | Adapted. Owns Float64 arrays and typed optional name and positive label. Plot state is optional until the first plot. A direct string-label display needs a typed label representation in the display record. | `src/moxie/_calibration_display.mojo` (constructor and fields), `tests/calibration/test_display.mojo`. |
| `CalibrationDisplay.from_predictions(...)` | Partial. Computes and plots a native reliability curve. Accepts Float64 arrays with exact integral labels through ±(2⁵³ − 1) and optional shared native axes. Explicit numeric positive labels use Float64 text formatting. Use `calibration_curve` for string-label binning. The display's positive-label field and factory validation are Float64-specific. | `src/moxie/_calibration_display.mojo` (factories), `tests/calibration/test_display.mojo`, `tests/calibration/check_parity.py`. |
| `CalibrationDisplay.from_estimator(...)` | Partial. Requires `CalibrationDisplayEstimator`, a binary probability response and ordered classes. Defaults to the second class and permits explicit positive-class selection. The trait consumes Float64 arrays, so native label wrappers and fitted bases outside that trait need explicit conversion or an adapter. | `src/moxie/_calibration_display.mojo`, `src/moxie/_calibration_estimator.mojo`, `tests/calibration/test_display.mojo`, `tests/calibration/check_parity.py`. |
| `CalibrationDisplay.plot`, `line_`, `ax_`, `figure_` | Adapted. Mutates in place and returns nothing. SVG uses owned snapshots, optional mutable axes for overlays and typed style options. `moxie.calibration_matplotlib.plot_matplotlib` takes a Python keyword dictionary and returns live Matplotlib artists independent of the native snapshots. | `src/moxie/_calibration_display.mojo`, `src/moxie/calibration_matplotlib.mojo`, `tests/calibration/test_display.mojo`, `tests/calibration/check_svg.py`, `tests/calibration/matplotlib/test_matplotlib.mojo`, `tests/calibration/matplotlib/check_matplotlib.py`. |
| Python state and pickle | Partial. Native experimental archives store config and learned state independently with an explicit schema. Supported bases have child codecs. Python pickle requires a Python binding. Unlisted bases and configurations need child schema support or codec extensions. | `src/moxie/calibration_serialization.mojo`, `tests/calibration/test_serialization.mojo`, `tests/calibration/test_numeric_serialization.mojo`, `tests/calibration/test_list_serialization.mojo`, `tests/calibration/test_nu_svc_adapter.mojo`. |

## Native extension API

| Public names | Contract and evidence |
| --- | --- |
| `CalibratedClassifier`, `CalibrationEstimator`, `CalibrationFitParams`, `CalibratedClassifierParams` | Capability, base-response trait, typed fit-record trait and configuration record. `src/moxie/_calibration_cv.mojo`, `src/moxie/_calibration_estimator.mojo`, `tests/calibration/test_capabilities.mojo`, `tests/calibration/test_fit_params.mojo`. |
| `CalibratedNumericClassifierCV`, `make_numeric_calibrator` | Preserve typed numeric array or List targets, including adjacent Int64 and UInt64 classes beyond Float64 precision. The factory infers supported array/declared label dtypes. `src/moxie/_calibration_cv.mojo`, `tests/calibration/test_typed_labels.mojo`, `tests/calibration/test_numeric_classifier_adapter.mojo`, `tests/calibration/check_numeric_classifier_adapter.py`. |
| `CalibratedStringClassifierCV` | Accepts `StringTarget`, uses the base's declared `StringTarget` or `List[String]` and returns strings in the native `StringTarget` container. `src/moxie/_calibration_cv.mojo`, `tests/calibration/test_string_list_labels.mojo`, `tests/calibration/check_string_list_labels.py`. |
| `ClassifierCalibrationAdapter`, `adapt_classifier`, `FrozenCalibrationEstimator` | Adapt compatible production classifiers or use a custom class reader. The frozen bridge keeps a fitted handle. Generic frozen LinearSVC calls need an explicit `adapt_classifier[Label]` to select the overload. `src/moxie/_calibration_estimator.mojo`, `src/moxie/_calibration_adapter.mojo`, `src/moxie/_calibration_frozen.mojo`, `tests/calibration/test_public.mojo`, `tests/calibration/parity_runner.mojo`. |
| `CalibrationCV`, `CalibrationSplit` | Typed CV configuration and owned indices with fold validation. `src/moxie/_calibration_splits.mojo`, `tests/calibration/test_splits.mojo`. |
| `CalibrationDisplayEstimator`, `CalibrationAxes`, `CalibrationFigure`, `CalibrationLine`, `MatplotlibCalibrationPlot`, `plot_matplotlib` | Typed binary response, owned native plotting state and an optional live Matplotlib renderer. `src/moxie/_calibration_display.mojo`, `src/moxie/calibration_matplotlib.mojo`, `tests/calibration/test_display.mojo`, `tests/calibration/matplotlib/check_matplotlib.py`. |
| `CalibratedCVAdapter`, `CalibratedNumericCVAdapter`, `CalibratedStringCVAdapter`, `CalibrationSearchValue` | Typed adapters for outer CV and searches. Select adapters, fit metadata and scorers explicitly. Search values cover the supported calibrator settings, and Python nested estimator grids require a separate binding. `src/moxie/_calibration_model_selection.mojo`, `tests/calibration/test_cv_routing.mojo`, `tests/calibration/check_cv_routing.py`. |
| `GroupedCalibratedCVAdapter`, `GroupedCalibratedNumericCVAdapter`, `GroupedCalibratedStringCVAdapter`, `GroupedCalibrationMetadata` | Typed inner groups and weights through outer CV, search and learning/validation curves with independent outer split groups. `src/moxie/_calibration_model_selection.mojo`, `tests/calibration/test_grouped_model_selection.mojo`, `tests/calibration/test_grouped_native_model_selection.mojo`, `tests/calibration/check_grouped_model_selection.py`. |
| Calibration archive schemas | The [schema matrix](../docs/calibration/family.md#native-model-files) lists the supported base, label and feature types. `src/moxie/calibration_serialization.mojo`, `tests/calibration/test_serialization.mojo`, `tests/calibration/test_numeric_serialization.mojo`, `tests/calibration/test_list_serialization.mojo`, `tests/calibration/test_nu_svc_adapter.mojo`. |

## Tracker disposition

| Part | Disposition and follow-up |
| --- | --- |
| 1. Production classifier adapter | Implemented for the typed dense contract. The adapter in `src/moxie/_calibration_adapter.mojo` prefers decisions and uses probabilities when needed for display. It covers the five Naive Bayes classifiers, LDA/QDA, LogisticRegression, LinearSVC, SVC, NuSVC and eligible ordered-class implementations such as RidgeClassifier, GaussianProcessClassifier and single-label MLPClassifier. Ordinary and frozen cases are in `tests/calibration/check_parity.py`, `tests/calibration/check_logistic_adapter.py`, `tests/calibration/check_discriminant_adapter.py`, `tests/calibration/check_numeric_classifier_adapter.py` and `tests/calibration/check_nu_svc_adapter.py`. `notebooks/calibration/plot_calibration.ipynb` uses production GaussianNB through the adapter. Other bases need the ordered classes, dense input and preferred response traits or a dedicated adapter. |
| 2. Splitter objects | Implemented for the four named native splitters. `tests/calibration/test_splits.mojo` and `tests/calibration/check_parity.py` cover KFold, seeded shuffled stratification and LeaveOneOut rejection. `tests/calibration/check_grouped_cv.py` checks grouped folds. The pinned pooled grouped reference needs precomputed folds because it passes only estimator fit metadata to `cross_val_predict`. Add further variants with explicit split contracts and oracle fixtures, or supply materialized folds. |
| 3. Default LinearSVC | Implemented. Default adapter config and seeded behavior live in `src/moxie/_calibration_cv.mojo` and `src/moxie/_calibration_estimator.mojo`. `tests/calibration/test_default_fit_routing.mojo`, `tests/calibration/default_fit_parity.py` and `tests/calibration/check_parity.py` check default construction, metadata, methods and ensemble variants. |
| 4. Dtype and label domains | Partial. Concrete Float32 feature support, typed numeric arrays/lists and string targets have shipped, including typed frozen bases. The public Float64 wrapper still requires exact integral labels. The native wrappers encode/decode their own domains and use Float64 calibration internally. Check `tests/calibration/test_typed_labels.mojo`, `tests/calibration/test_string_list_labels.mojo` and `tests/calibration/check_numeric_classifier_adapter.py`. Shared label-domain composition remains with #12 part 1 / #28 part 1 option B, referenced by #32 part 4. Extend the curve/display input boundary independently where needed. |
| 5. Numax scalar math | Resolved for `exp` and `log` in `src/moxie/_calibration_algorithms.mojo`. `std.math.log1p` remains for its near-zero stability. Revisit when the numerical owner supplies an equivalent approved primitive and run the pinned sigmoid/temperature fixtures in `tests/calibration/check_parity.py`. |
| 6. Documented deferrals | Typed fit records, fit/score weight requests, groups, native tags, named columns, parallel folds and Matplotlib rendering have shipped. Native archives cover listed variants of LinearSVC, SVC, NuSVC, Naive Bayes and LDA/QDA. Remaining persistence work for LogisticRegression and Pipeline depends on child schemas. The family guide lists codec restrictions such as custom class readers and LDA/QDA covariance estimators. Shared metadata discovery and Python bindings still account for the differences above. |
| Sparse scope update | Deferred by the maintainer. The estimator accepts dense matrices and numeric tables. Sparse storage and sparse-dependent paths remain in the separate local sparsity tracker. Add calibration-level parity only after a supported sparse ABI and compatible base responses are available. |

## Known issues and follow-ups

- Curve ingestion now normalizes strided vectors and single columns in sample
  order. Cube-root bin counts use the same power expression before rounding
  up as the pinned reference. The locked toolchain's former `cbrt`
  expression gave four bins at 27 samples and seven at 216. The pinned
  reference gives three and six. The focused contract covers invalid shapes
  and the oracle covers both strategies at and around perfect cubes.
- Extend display factories to common numeric and string label representations
  with typed positive-class selection. Add factory parity for one-class
  evaluation subsets, negative-stride inputs and explicit string labels.
- Keep shared metadata and label-domain follow-ups with their current owners in
  [common family requirements](../COMMON-FAMILY-REQUIREMENTS.md). New paths
  should check alias routing, row selection and errors for unused keys.
- Extend dense SVM calibration to pairwise input only when the adapter can
  slice both feature axes consistently across folds. Multiclass one-vs-one
  scores would also need an explicit mapping from pairwise responses to class
  probabilities. See the restrictions in `src/moxie/_calibration_estimator.mojo`.
- Match child schemas before adding calibrated LogisticRegression or Pipeline
  persistence. Test separately configured and fitted children, frozen state and
  rejection of incompatible archives.
- Native default CV permits the supported minority-class case without sklearn's
  warning. A warning facility or explicit native diagnostic needs a contract
  before exposing warning categories and filtering.
- Historical gallery evidence includes the checked-in
  `notebooks/calibration/plot_calibration.ipynb` and
  `notebooks/calibration/plot_compare_calibration.ipynb`. No calibration
  notebook or Frozen gallery example was rerun in the scoped contract pass.
  `plot_calibration_curve.py` and `plot_calibration_multiclass.py` have no
  checked-in calibration companion notebooks. Replay the gallery with
  production adapters and record per-example outcomes.

## Delivery and PR disposition

The supplied open implementation PR list was empty. Tracking PR #11 is the
administrative closure candidate. The earlier `moxie-ticket-11` worktree was
clean at `636dcd35`, an ancestor of audited main. Its native-label NuSVC
archive codecs, documentation and tests in
`tests/calibration/test_nu_svc_adapter.mojo` are already integrated. There were
no unique pending source changes to salvage.

The October verification report's 183-case run and notebook accounting are
historical. The November delivery reports through `11-057` record incremental
landings. In particular the October limits on production adapters, default
estimator, typed features, splitters, metadata, Matplotlib and archives have
been overtaken by the source and tests named above.

## Validation

- Live assembly and module precompilation passed with locked Mojo 1.0.0
  (`ed45d567`). The existing locked Snappy package supplied the local
  manifest asset. All assembled sources came from their current local owners.
- `python tests/calibration/check_parity.py` passed **831** cases, including
  12 cube-root boundary cases and two Float32 column cases added here. The
  runner was compiled with `-O3 --fp-mode=contract=off`. The oracle executed
  source bytes from the pinned local commit using the existing support wheels.
  It retained the family tolerances of `2e-12 * (1 + abs(expected))` for curves
  and isotonic, and `5e-6 * (1 + abs(expected))` for optimized probabilities
  where stopping criteria and solver arithmetic differ.
- The calibration estimator, capability and strided-curve contracts passed.
  The strided-curve regression raised on the prior implementation.
  The focused split, composition, trait, display, SVG, isotonic reuse and
  negative compilation checks passed. The isolated public consumer built
  using the assembled namespace and produced an SVG. The optional Matplotlib
  oracle passed for artist identity, labels and styles.
- Fresh scoped oracle runs covered the default estimator's fit routing,
  typed base fit records, outer CV, search and independently weighted scorers,
  typed LDA/QDA, and ordinary and frozen NuSVC. NuSVC class order, predictions
  and accuracy matched exactly, with maximum probability differences of
  `1.59e-8` and `9.74e-9` respectively. The native NuSVC archive contract
  passed.
- The broader calibration contract build was stopped at
  `tests/calibration/test_grouped_cv.mojo` after the scoped checks. The inner
  grouped CV oracle remains separate coverage. The
  [cross-family audit](cross_family.md#current-reruns) reran native outer
  grouped CV, search and curves for Int64, UInt64 and string GaussianNB
  labels. The numeric split target uses the same class domain as fit, preserving the
  adjacent wide UInt64 classes in default stratification and explicit splits.

- The cross-family audit also checked SVC, NuSVC and LinearSVC native
  `List[UInt64]` calibration, including archive round trips and exact class
  identity. The Float64 bridge rejects classes outside its safe integral
  range. See the [SVM calibration contract](../families/svm/docs/api-surface.md#class-labels).
