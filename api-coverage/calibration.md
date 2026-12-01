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
| `method`, `ensemble` | Implemented for sigmoid, isotonic and temperature, with per-fold averaging or pooled out-of-fold calibration followed by full base fit. Auto pools a frozen base. Temperature ensemble folds missing training classes raise because temperature uses one jointly normalized class response. Invalid component response shapes and probabilities raise. | `src/moxie/_calibration_cv.mojo` (`response`, `_CalibratedClassifier`, `_fit_using`), `src/moxie/_calibration_algorithms.mojo`, `tests/calibration/test_calibration.mojo`, `tests/calibration/test_isotonic_reuse.mojo`, `tests/calibration/check_parity.py`. |
| `cv` | Partial. None, integers, typed KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold and materialized `List[CalibrationSplit]` work. LeaveOneOut raises as in sklearn. Shuffled native splitters require an integer seed. Other splitter classes and iterable split sources must be materialized because the variant has a fixed set of types. Pooled test splits must partition the samples. | `src/moxie/_calibration_splits.mojo`, `tests/calibration/test_splits.mojo`, `tests/calibration/test_grouped_cv.mojo`, `tests/calibration/check_grouped_cv.py`, `tests/calibration/check_parity.py`. |
| `n_jobs` | Adapted. None and 1 are serial, positive and negative values select native CPU workers using fold-count caps, zero raises. No Python joblib backend. | `src/moxie/_calibration_cv.mojo` (`_fit_using`), `tests/calibration/test_calibration.mojo`, `tests/calibration/check_parity.py`. |
| `fit(X, y, sample_weight=None, **fit_params)` | Partial. Fluent mutable borrow, with dense Float64/Float32 or numeric named tables and explicit weights. Ordinary fit replaces learned state, and failed fit preserves the last successful state. `CalibrationFitParams` records explicitly slice per-row fields and forward to base clones. Separately, a typed weight dictionary and typed groups feed supported fit routes. Arbitrary Python keyword dictionaries and data containers have no binding. | `src/moxie/_calibration_cv.mojo` (fit overloads, `_fit_using`), `tests/calibration/test_fit_params.mojo`, `tests/calibration/check_fit_params.py`, `tests/calibration/test_typed_tables.mojo`, `tests/calibration/check_typed_tables.py`, `tests/calibration/test_public.mojo`. |
| `predict_proba(X)`, `predict(X)`, `score(X, y, sample_weight=None)` | Adapted. Owned Float64 probabilities in class order, first-class tie break and accuracy with optional weights. Typed wrappers return native labels. Concrete Float32 features can be widened to the Float64 calibration boundary. Generic trait types remain static. Inference raises before successful fit. | `src/moxie/_calibration_cv.mojo` (inference and scoring), `tests/calibration/test_contracts.mojo`, `tests/calibration/test_typed_labels.mojo`, `tests/calibration/check_parity.py`. |
| `classes_`, `n_features_in_`, `feature_names_in_` | Adapted. Core exposes ordered classes, input width, and optional table names. Native-label wrappers expose owned typed classes and a names accessor. Names come from calibration input, including with frozen bases. Tables must match learned name order and unnamed arrays are accepted positionally without a warning. sklearn takes attributes from the fitted base where available. | `src/moxie/_calibration_cv.mojo` (learned fields and table overloads), `tests/calibration/test_calibration.mojo`, `tests/calibration/test_typed_tables.mojo`, `tests/calibration/check_typed_tables.py`. |
| `calibrated_classifiers_` | Adapted. The core exposes a list of native pairs with base estimator, class order, method and fitted calibrators. Sigmoid coefficients, isotonic thresholds and temperature beta are held in typed records. Native-label wrappers retain encoded fitted pairs in their core model and expose decoded classes and predictions. | `src/moxie/_calibration_cv.mojo` (`_CalibratedClassifier` and wrapper storage), `src/moxie/_calibration_algorithms.mojo`, `tests/calibration/test_calibration.mojo`, `tests/calibration/test_serialization.mojo`. |
| `get_params(deep=True)`, `set_params(**params)` | Adapted. The owned record keeps a typed base estimator. Nested params are reached through the base record. Core keyword updates are available, and the full record supports resets and the native-label wrappers. Python's flattened nested keys would require a dynamic parameter binding. | `src/moxie/_calibration_cv.mojo` (`CalibratedClassifierParams`, parameter methods), `tests/calibration/test_calibration.mojo`, `tests/calibration/test_composition.mojo`. |
| `clone`, fitted-state hooks | Adapted. Configuration clone is unfitted. A frozen child survives cloning as a fitted snapshot. Fixed fields exist before fit and native fitted-state checks guard inference. | `src/moxie/_calibration_cv.mojo` (`__sklearn_clone__`, `__sklearn_is_fitted__`), `src/moxie/_calibration_frozen.mojo`, `tests/calibration/test_composition.mojo`, `tests/calibration/test_public.mojo`. |
| `get_metadata_routing`, `set_fit_request`, `set_score_request` | Partial. Native fit and score request records support direct, aliased, declined and unset weight requests, with a separate group route. Pipeline and model-selection adapters implement named consumers. Python's graph and general metadata require shared discovery and forwarding across parents. | `src/moxie/_calibration_cv.mojo`, `src/moxie/_calibration_model_selection.mojo`, `tests/calibration/test_composition.mojo`, `tests/calibration/test_cv_routing.mojo`, `tests/calibration/test_cv_multimetric_routing.mojo`, `tests/calibration/test_permutation_routing.mojo`, `tests/calibration/test_grouped_native_model_selection.mojo`. |
| `__sklearn_tags__` | Partial. Native tags expose the two-dimensional feature contract and skip-test flag. Sparse and Array API flags are unavailable because neither capability is in the calibration input contract. | `src/moxie/_calibration_cv.mojo`, `tests/calibration/test_tags.mojo`, `tests/calibration/check_tags.py`. |
| `calibration_curve(y_true, y_prob, *, pos_label=None, n_bins=5, strategy="uniform")` | Partial. Uniform and quantile bins, explicit count or `"cube_root"`, inferred standard positive class, explicit numeric or string positive class, and occupied-bin Float64 results. Numeric targets and probabilities are Float32/Float64 vectors. String labels use `List[String]`. Exact integer domains, single-column inputs and arbitrary Python array-like conversion need typed overloads or a binding. Native validation requires finite inputs. The cube-root bin count uses `cbrt`, which can round differently from the reference power at integer boundaries. | `src/moxie/_calibration_curve.mojo`, `tests/calibration/test_curve_types.mojo`, `tests/calibration/test_calibration.mojo`, `tests/calibration/check_parity.py`. |
| `CalibrationDisplay(prob_true, prob_pred, y_prob, *, estimator_name=None, pos_label=None)` and input attributes | Adapted. Owns Float64 arrays and typed optional name and positive label. Plot state is optional until the first plot. A direct string-label display needs a typed label representation in the display record. | `src/moxie/_calibration_display.mojo` (constructor and fields), `tests/calibration/test_display.mojo`. |
| `CalibrationDisplay.from_predictions(...)` | Partial. Computes and plots a native reliability curve. Accepts Float64 arrays with integral labels and optional shared native axes. Use `calibration_curve` for string-label binning. The display's positive-label field and factory validation are Float64-specific. | `src/moxie/_calibration_display.mojo` (factories), `tests/calibration/test_display.mojo`, `tests/calibration/check_parity.py`. |
| `CalibrationDisplay.from_estimator(...)` | Partial. Requires `CalibrationDisplayEstimator`, a binary probability response and ordered classes. Defaults to the second class and permits explicit positive-class selection. The trait consumes Float64 arrays, so native label wrappers and fitted bases outside that trait need explicit conversion or an adapter. | `src/moxie/_calibration_display.mojo`, `src/moxie/_calibration_estimator.mojo`, `tests/calibration/test_display.mojo`, `tests/calibration/check_parity.py`. |
| `CalibrationDisplay.plot`, `line_`, `ax_`, `figure_` | Adapted. Mutates in place and returns nothing. SVG uses owned snapshots, optional mutable axes for overlays and typed style options. `moxie.calibration_matplotlib.plot_matplotlib` renders to actual Matplotlib axes, takes a Python keyword dictionary and returns live artist handles. It does not update the native snapshot records. | `src/moxie/_calibration_display.mojo`, `src/moxie/calibration_matplotlib.mojo`, `tests/calibration/test_display.mojo`, `tests/calibration/check_svg.py`, `tests/calibration/matplotlib/test_matplotlib.mojo`, `tests/calibration/matplotlib/check_matplotlib.py`. |
| Python state and pickle | Partial. Native experimental archives store config and learned state independently with an explicit schema. Supported bases have child codecs. Python pickle requires a Python binding. Unlisted bases and configurations need child schema support or codec extensions. | `src/moxie/calibration_serialization.mojo`, `tests/calibration/test_serialization.mojo`, `tests/calibration/test_numeric_serialization.mojo`, `tests/calibration/test_list_serialization.mojo`, `tests/calibration/test_nu_svc_adapter.mojo`. |

Mojo-specific exports include the `CalibratedClassifier` capability,
`CalibrationEstimator`, `ClassifierCalibrationAdapter` / `adapt_classifier`,
`FrozenCalibrationEstimator`, the numeric and string calibrators and
`make_numeric_calibrator`, typed params and splits, and the display records
and trait. The three ordinary and three grouped model-selection adapters
use `CalibrationSearchValue` and, on grouped paths,
`GroupedCalibrationMetadata`. See the [API guide](../docs/calibration/api-surface.md)
and [family guide](../docs/calibration/family.md) for signatures and examples.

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

- Match the pinned cube-root bin-count expression at perfect cubes and cover
  samples placed on the resulting bin boundaries. Extend curve ingestion to
  one-column arrays with logical ordering for strided views.
- Extend display factories to common numeric and string label representations
  with typed positive-class selection. Add factory parity for one-class
  evaluation subsets, negative-stride inputs and explicit string labels.
- Keep shared metadata and label-domain follow-ups with their current owners in
  [common family requirements](../COMMON-FAMILY-REQUIREMENTS.md). New paths
  should check alias routing, row selection and errors for unused keys.
- Match child schemas before adding calibrated LogisticRegression or Pipeline
  persistence. Test separately configured and fitted children, frozen state and
  rejection of incompatible archives.
- Native default CV permits the supported minority-class case without sklearn's
  warning. A warning facility or explicit native diagnostic needs a contract
  before exposing warning categories and filtering.
- Gallery evidence is limited to the checked-in
  `notebooks/calibration/plot_calibration.ipynb` and
  `notebooks/calibration/plot_compare_calibration.ipynb`. Full gallery and
  cross-family Frozen example parity remains unverified because those examples
  were not rerun here. Replay them with production adapters and record
  per-example outcomes before claiming coverage.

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

Finalization started live assembly and the scoped calibration contract gate
using the existing locked Mojo environment. Finalization outcomes will be
recorded here after the run. The available pinned oracle uses source bytes
from the local reference commit and the existing validation wheels, as
specified by `tests/calibration/requirements-parity.txt`.
