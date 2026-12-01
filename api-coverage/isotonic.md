# Isotonic API coverage

Tracking PR #9. Audited Moxie main at `888cd33c` against local scikit-learn
1.10.dev0 at `4358542a1bd39af2e7e1cbace8b9fed067473c5b`. The reference exports
are listed in `sklearn/isotonic.py`. All three have native Mojo implementations.
Source paths below are relative to the Moxie root. The validation section
distinguishes finalization runs from earlier delivery evidence.

| Public API or member | Coverage and Mojo behavior | Implementation and evidence |
| --- | --- | --- |
| `IsotonicRegression(*, y_min=None, y_max=None, increasing=True, out_of_bounds="nan")` | Adapted. Compile-time Float64 (default) or Float32. Dense NDArrays are the trait types. Concrete List overloads remain available. | `src/moxie/isotonic.mojo` (`IsotonicRegression`); `tests/isotonic/test_public.mojo`, `tests/isotonic/test_float32.mojo`. |
| `y_min`, `y_max` | Implemented as optional Float64 bounds. Clipping follows fitting and rounds in the output dtype. Crossed bounds select the upper bound. Fit rejects NaN and permits infinities. See persistence below for the archive limit. | `src/moxie/isotonic.mojo` (`__init__`, `_fit`, helper overloads); `tests/isotonic/test_reference_edges.mojo`, `tests/isotonic/check_parity.py`. |
| `increasing` | Adapted. `Increasing = Variant[Bool, String]` accepts Bool and validates `"auto"` during fit. Auto ranks the original data before filtering weights. | `src/moxie/isotonic.mojo` (`Increasing`, `_fit`); `tests/isotonic/test_isotonic.mojo`, `tests/isotonic/test_reference_edges.mojo`. |
| `out_of_bounds` | Implemented. Default `"nan"`, plus `"clip"` and `"raise"`. Raise is bound when building the interpolator. Clip is read during inference. A single fitted knot stays constant in all modes. | `src/moxie/isotonic.mojo` (`_fit`, `_interpolate`, `predict`); `tests/isotonic/test_isotonic.mojo`, `tests/isotonic/check_parity.py`. |
| `fit(X, y, sample_weight=None)` | Adapted. Fluent mutable borrow. Finite X has shape `(n,)` or `(n,1)`, with flat y and optional same-dtype weights. Nonpositive weights are removed and at least one must remain. Successful refits replace state, failed fits preserve it. | `src/moxie/isotonic.mojo` (`fit`, `_fit`); `tests/isotonic/test_public.mojo`, `tests/isotonic/test_isotonic.mojo`, `tests/isotonic/check_parity.py`. |
| `predict(T)` | Adapted. Requires fit and finite, nonempty queries. Returns an owned rank-one array or flat List in input order. | `src/moxie/isotonic.mojo` (`predict`); `tests/isotonic/test_isotonic.mojo`, `tests/isotonic/parity_runner.mojo`. |
| `transform(T)` | Adapted. Same dense/List results as prediction. Use `transform_output` or `transform_table` for selected/labeled results. | `src/moxie/isotonic.mojo` (transform overloads); `tests/isotonic/test_public.mojo`, `tests/isotonic/check_parity.py`. |
| `fit_transform(X, y=None, **fit_params)` | Adapted. Requires y. Direct optional or borrowed vector weights are the supported training metadata. Use the explicit table/selected methods for labeled results. | `src/moxie/isotonic.mojo` (training transform overloads); `tests/isotonic/test_public.mojo`, `tests/isotonic/check_parity.py`. |
| `score(X, y, sample_weight=None)` | Adapted. R² accumulates in the estimator dtype and returns Float64. Accepts dense column targets as well as flat targets, plus flat signed weights. All-zero or cancelling totals raise. After validation, a singleton returns NaN with a diagnostic. | `src/moxie/isotonic.mojo` (`score`, `_score`); `tests/isotonic/test_public.mojo`, `tests/isotonic/test_reference_edges.mojo`, `tests/isotonic/check_parity.py`. |
| `get_feature_names_out(input_features=None)` | Adapted. Requires fit, ignores the supplied names, and returns a fresh `List[String]` containing `isotonicregression0`. | `src/moxie/isotonic.mojo` (`get_feature_names_out`); `tests/isotonic/test_isotonic.mojo`, `tests/isotonic/test_public.mojo`. |
| `get_params(deep=True)` | Adapted. Owned `IsotonicRegressionParams` with the four configuration fields. No nested estimators. | `src/moxie/isotonic.mojo` (`get_params`, params record); `tests/isotonic/test_isotonic.mojo`. |
| `set_params(**params)` | Adapted. Record replacement and named updates return a mutable borrow. Clear a bound through the record because the named overload treats an empty Optional as omission. | `src/moxie/isotonic.mojo` (`set_params`); `tests/isotonic/test_isotonic.mojo`, `tests/isotonic/test_reference_edges.mojo`. |
| `clone`, `__sklearn_clone__` | Adapted. Copies settings, metadata requests and native output selection into an unfitted estimator. `copy()` preserves fitted state in independent storage. | `src/moxie/isotonic.mojo` (`__sklearn_clone__`); `tests/isotonic/test_isotonic.mojo`, `tests/isotonic/test_public.mojo`. |
| `check_is_fitted`, `__sklearn_is_fitted__` | Adapted. Fixed Mojo fields exist before fit and a flag controls fitted access. Inference raises a Mojo `Error` with a `NotFittedError` prefix. sklearn uses attribute presence for this estimator. | `src/moxie/isotonic.mojo` (fit state and inference); `src/moxie/base.mojo`; `tests/isotonic/test_isotonic.mojo`. |
| `X_min_`, `X_max_` | Implemented as fitted dtype scalars. Endpoints reflect the weighted, consolidated domain. | `src/moxie/isotonic.mojo` (`_fit`); `tests/isotonic/test_reference_edges.mojo`, `tests/isotonic/parity_runner.mojo`. |
| `X_thresholds_`, `y_thresholds_` | Adapted. Same-dtype Lists of fitted knots and their values, with interior points of constant plateaus removed. | `src/moxie/isotonic.mojo` (`_fit`); `tests/isotonic/test_reference_edges.mojo`, `tests/isotonic/parity_runner.mojo`. |
| `increasing_` | Implemented, including tied-rank automatic selection and decreasing on undefined correlation. | `src/moxie/isotonic.mojo` (`_fit`); `tests/isotonic/test_reference_edges.mojo`, `tests/isotonic/check_parity.py`. |
| `f_` | Adapted. Native method, with empty/NaN queries and fit-time raise behavior. With multiple knots dense queries retain their rank, including rank zero. A single knot accepts a rank-one query and repeats the constant. | `src/moxie/isotonic.mojo` (`f_`, `_interpolate`); `tests/isotonic/check_parity.py`, `tests/isotonic/parity_runner.mojo`. |
| `isotonic_regression(y, *, sample_weight=None, y_min=None, y_max=None, increasing=True)` | Adapted. Native ordered PAVA, with post-fit clipping and strictly positive weights according to SciPy's comparison. NaN/+inf weights can propagate through the arithmetic. Dense inputs must be same-dtype Float32/Float64. The generic List overload currently lacks this dtype guard, and can silently round a fractional solution into integers. Direct reusable List weights also need an Optional/copy, unlike dense weights. | `src/moxie/isotonic.mojo` (helper overloads); `tests/isotonic/test_isotonic.mojo`, `tests/isotonic/test_float32.mojo`, `tests/isotonic/check_parity.py`. |
| `check_increasing(x, y)` | Adapted. Equal-length flat Lists or dense vectors/single columns. Infinities are ranked. Empty, NaN and constant data give false. General multivariable `spearmanr` matrices are outside the documented one-variable-per-input signature. | `src/moxie/isotonic.mojo` (`check_increasing`, `_spearman_correlation`); `tests/isotonic/test_reference_edges.mojo`, `tests/isotonic/check_parity.py`. |
| Float32 / Float64, array-like conversion | Partial. Users supply the chosen dtype and a native List or NDArray, with explicit conversion for integers and mixed dtypes. NuMojo handles strided dense inputs in logical order. Python coercion needs a binding. The reference rejects sparse fit input. | `src/moxie/isotonic.mojo` (`_vector`, `_single_column`, type aliases); `tests/isotonic/compile_fail/mixed_dtype.mojo`, `tests/isotonic/test_public.mojo`, [scope](../docs/isotonic/scope.md). |
| `set_output(transform=None)` | Partial. `"default"` and native `"table"` select a typed output variant through `fit_transform_output` / `transform_output`. Explicit `*_table` methods return an owned positional `ColumnTable`. Pandas/Polars modes raise because there is no shared Python container binding. | `src/moxie/isotonic.mojo` (output methods); `tests/isotonic/test_public.mojo`, `tests/isotonic/test_model_selection.mojo`, `tests/isotonic/check_parity.py`. |
| `set_fit_request`, `set_score_request`, `get_metadata_routing` | Partial. Typed fit/score sample-weight requests support opt-in, aliases, decline and unset. Available through the corresponding Pipeline and model-selection entry points. The owned snapshot represents these two methods. A Python routing graph and arbitrary keys/consumers require shared routing or bindings. | `src/moxie/isotonic.mojo` (request methods), `src/moxie/_isotonic_adapters.mojo` (`route_*`), `src/moxie/metadata_routing.mojo`; `tests/isotonic/test_public.mojo`, `tests/isotonic/test_model_selection.mojo`, `tests/isotonic/check_parity.py`. |
| `__sklearn_tags__` | Adapted. Native `get_tags` reports isotonic shape tags `one_d_array=True`, `two_d_array=False`, and `_skip_test=False`. Other shared estimator/capability information relies on native traits. | `src/moxie/isotonic.mojo` (tag method); `tests/isotonic/test_public.mojo`, `tests/isotonic/check_parity.py`. |
| `__getstate__`, `__setstate__` / persistence | Adapted. `IsotonicRegressionSchema[dtype]` v3 stores typed configuration, fitted state, requests and output mode. Reads v1/v2 and rebinds raise behavior from saved configuration. Fit can produce infinite or nonfinite thresholds under extreme inputs, but the schema rejects nonfinite state on save/load per the tracker validation contract. Python pickle requires the Python runtime and binding. | `src/moxie/isotonic_serialization.mojo`; `tests/isotonic/test_serialization.mojo`, `tests/isotonic/check_parity.py`. |
| Warnings | Adapted. Automatic-fit diagnostics use owned `fit_warnings`. Direct direction and singleton-score diagnostics go to stderr with categories and messages. Python warning filters and stack locations require a Python binding. | `src/moxie/isotonic.mojo` (`_direction_warnings`, `_fit`, `_score`); `tests/isotonic/check_parity.py` checks message order, `tests/isotonic/test_public.mojo` and `tests/isotonic/test_serialization.mojo` check state. |
| Python estimator reflection and rich display | Unsupported. Typed parameter and capability APIs cover native inspection. The family has no Python estimator object or HTML display hook. | [Shared estimator contract](../docs/interfaces.md). |

Mojo-only public names include `Increasing`, `IsotonicRegressionParams`, the
adapter/scorer/search value and the native schema. The adapters expose typed
fit and score metadata helpers. Search results use rank-one NDArrays even
when the adapter consumes Lists. Native `predict` and ordinary `transform`
preserve their static return types independently of selected output mode.

## Tracker disposition

| Part | Disposition and follow-up |
| --- | --- |
| 1. NDArray input and Pipeline | Implemented through the NDArray trait path with List compatibility overloads. `tests/isotonic/check_parity.py` and `tests/isotonic/parity_runner.mojo` exercise column-shaped X through StandardScaler and compare prediction, labeled output, weighted training and scoring. Isotonic can also be a supervised weighted prefix when the next step consumes rank-one arrays. The native prefix/terminal routing is governed by [Pipeline's contract](../docs/pipeline/sequential.md). |
| 2. Built-in CV/search | Implemented. `src/moxie/_isotonic_adapters.mojo` supplies `IsotonicCVAdapter`, `IsotonicScorer` and `IsotonicSearchValue` for dense, flat List and one-column List paths. `tests/isotonic/test_model_selection.mojo` covers CV, out-of-fold prediction, grid/randomized search, scorer requests and post-refit outputs. `tests/isotonic/check_parity.py` and `tests/isotonic/parity_runner.mojo` supply pinned comparisons for selected CV and search paths. Explicit scorer and typed adapter arguments replace dynamic Python dispatch. |
| 3. Persistence | Implemented under `src/moxie/isotonic_serialization.mojo`. `tests/isotonic/test_serialization.mojo` covers fitted/unfitted state, both dtypes, legacy versions, invalid archives and reload rebinding. Keep the finite-state rule unless the schema owner explicitly expands the wire contract. Any expansion needs round trips for fitted infinite thresholds and documented interpolation behavior after reload. |
| 4. Direction and interpolator validation | Implemented for the tracker cases. `check_increasing` ranks infinities and returns false for empty or NaN data. `f_` accepts empty and NaN queries. The estimator's ordinary prediction still validates finite nonempty inputs. See the helper and interpolator fixtures in `tests/isotonic/check_parity.py`. |
| 5. Shared deferred surfaces | Native tags, warning diagnostics, typed weight requests and labeled/selected output have shipped. Keep pandas/Polars and Python-level routing/warning integration with the shared owners in [common requirements](../COMMON-FAMILY-REQUIREMENTS.md) and [interfaces](../docs/interfaces.md). After a container binding exists, test modes and index preservation on direct transforms and scaler Pipeline output. After shared graph/forwarding capabilities expand, test newly supported parent entry points with independent aliases. |
| Consolidated classifier label/component contract | Cross-family follow-up at #12 part 1 / #28 part 1 option B, referenced by #32 part 4. Isotonic is a regressor and declares no classifier label domain. Calibration consumes its List fit/predict API in `src/moxie/_calibration_algorithms.mojo` and owns the classifier-facing contract. `tests/calibration/test_isotonic_reuse.mojo` is the integration check. |

## Known issues and follow-ups

- Align the List helper boundary with the dense helper. Reject unsupported
  dtype specializations explicitly and exercise borrowed same-dtype weight
  Lists in both supported precisions.
- A fitted archive needs finite monotone thresholds. For ordinary finite
  models the native schema round-trips both dtypes. A future extension for
  infinite/NaN fitted results must define admissible state and prediction
  invariants before relaxing its validator.
- The oracle and native training use typed float vectors. A Python binding
  would need coercion, exception translation and Python display, warning and
  output semantics. Native-only tests cannot establish those behaviors.
- In multimetric refit scoring, the Mojo adapter resolves a selected scorer's
  alias to weights. The pinned sklearn search path can pass the alias through
  as a metric keyword and raise. Keep this explicit native routing behavior
  documented in [the API guide](../docs/isotonic/api.md#sample-weight-requests).

## Delivery and PR disposition

The supplied open implementation PR list is empty. Tracking PR #9 is the
administrative closure candidate. The earlier `moxie-ticket-09` worktree
was clean at `18df8255`, an ancestor of audited main. Its borrowed List
score overloads and corresponding public/weighted-oracle tests match main.
There are no unique pending worktree changes to integrate. The November
delivery JSON reports describe intermediate landings, including this change.
The October reference map describes an earlier List-only state and is
historical evidence for the original tracker, not the current coverage.

## Validation

- Finalization invoked live assembly, scoped isotonic contracts, the example,
  isolated consumer, the mixed-dtype rejection probe and pinned parity from
  the existing locked Mojo 1.0.0 environment. Outcomes are recorded after
  the running checks complete.
- The earlier notebook `notebooks/isotonic/plot_isotonic_regression.ipynb`
  and October/November delivery reports are historical evidence. The notebook
  has since been updated for native NDArray/Pipeline and persistence.
