# Impute API coverage and tracker #6 disposition

Audited 2026-12-01 at Moxie `6a70be8a` against the clean local scikit-learn
checkout at `4358542a1bd39af2e7e1cbace8b9fed067473c5b`. The reference public
exports are `SimpleImputer`, `MissingIndicator`, `KNNImputer` and
`IterativeImputer`. Their bodies are in `sklearn/impute/_base.py`, `_knn.py`
and `_iterative.py`. For Moxie, source and test paths in the tables are relative
to [families/impute](../families/impute) unless specified otherwise. They resolve
through the live [family manifest](../families/impute/DEPENDENCIES.json).
Coverage applies to the documented native inputs and routes.

The shared dense contract selects Float32 or Float64 at compile time. The
reference also accepts Float16 on routes where its validation preserves that
dtype. Supporting it would require storage, reduction and regressor contracts
for Float16. Python array-like conversion has no native generic equivalent.

## Public API

| Public API or capability | Coverage and Mojo behavior | Implementation and evidence |
| --- | --- | --- |
| `SimpleImputer` constructor | Dense Float32/64 with `missing_values` (NaN or typed numeric scalar), `strategy="mean"` (also median, most_frequent, constant, native callable), `fill_value=None` (numeric zero), `copy=True`, `add_indicator=False`, and `keep_empty_features=False`. A callback implements `ColumnStrategy` over an owned Float64 vector. Boolean arrays promote to Float64 for mean, median and callable. Constant and most-frequent reject raw Boolean arrays as at the pin. | `algorithms/simple/src/moxie/impute/_simple.mojo`, `algorithms/simple/tests/parity.py`, `test_simple.mojo`, `test_parameters.mojo`, `test_reference_edges.mojo` in the same tests directory. |
| `SimpleImputer.fit`, `transform`, `fit_transform` | Dense arrays, strided views and numeric `ColumnTable`. Table dtype is explicit and numeric columns are cast before masking. Floating replay can select the other floating dtype explicitly. Ordinary output is owned for both copy settings. `transform_inplace` requires writable floating input, unchanged width, and no indicators. | `_simple.mojo`, `algorithms/simple/tests/parity.py`, `algorithms/simple/tests/integration/labeled_output{.mojo,_parity.py}`. |
| `SimpleImputer.inverse_transform` | Numeric output is Float64, requires indicators and restores only missingness recorded in those indicators. The pinned fully flagged traversal edge raises the corresponding bounds error in Mojo. | `_simple.mojo`, `algorithms/simple/tests/parity.py`, `integer_parity.py` in the same directory. |
| `SimpleImputer.statistics_`, `indicator_`, `n_features_in_`, `feature_names_in_`, `get_feature_names_out` | The compatibility statistics field is Float64. `get_statistics()` exposes Float32 median or exact typed constants with absent entries for dropped columns. The optional indicator records original indices. Names come from `fit_named` or the table, or are generated on positional input. Numeric and string specializations record drop diagnostics once in `fit_warnings`; the reference emits them on transform. | `_simple.mojo`, `algorithms/simple/src/moxie/impute/_string.mojo`, `algorithms/simple/tests/{parity,integer_parity,string_parity}.py`, `test_lifecycle.mojo` in the same directory. |
| `IntegerSimpleImputer` | Signed and unsigned integer inputs. Constant and most-frequent return integer results, mean/median/callable return Float64 through a typed variant. Promotion can merge large integer values. Exact constants are preserved through the fill and typed getter. A rounded mode outside Int64/UInt64 range raises to avoid an undefined cast. Some labeled integer results use a named-array wrapper because native tables only store Int64 integer columns. | `_simple.mojo`, `algorithms/simple/tests/integer_parity.py`, `test_integer.mojo`, `integration/labeled_integer{.mojo,_parity.py}` under the same test directory. |
| `StringSimpleImputer`, `MixedStringSimpleImputer`, `StringMatrix`, `StringImputationResult` | Owned string cells with missing tags or an exact string sentinel. Choose constant or most-frequent explicitly. The mixed-result variant can produce the pinned integer zero for retained fit-empty most-frequent columns while preserving observed strings. The string-only and categorical string outputs cannot represent that integer. Indicators use separate Boolean storage. String inverse is unsupported because the reference's reconstruction uses Float64, which cannot hold arbitrary strings. | `_string.mojo`, `algorithms/simple/tests/{string_parity.py,test_string.mojo}`, `algorithms/simple/tests/integration/labeled_string{.mojo,_parity.py}`. |
| `CategoricalStringImputer`, `CategoricalNumericImputer` | Constant/mode on a list or named table with one category domain per stage. The numeric stage defaults to most-frequent. It exposes `fit_warnings` and an explicit `set_params(fill_value=None)` reset. Compatible raw columns can accompany categorized columns. Numeric domains preserve exact typed values. The native output can feed an encoder as a typed list or keep names and rows in a table. Appended Boolean indicators require a separate stage because the output list has one domain. Numeric reductions and mixed-cell columns are outside this representation. | `_string.mojo`, `algorithms/simple/src/moxie/impute/_categorical_numeric.mojo`, `algorithms/simple/tests/integration/{labeled_string,categorical_numeric}{.mojo,_parity.py}`. |
| `MissingIndicator`, `StringMissingIndicator` constructors | `missing_values` uses numeric equality, a string sentinel, or a categorical missing tag; `features="missing-only"` and `"all"` work, with `error_on_new=True` applying only to missing-only. `sparse="auto"` and `False` return dense output. `True` raises under the sparsity deferral. | `algorithms/simple/src/moxie/impute/_indicator.mojo`, `_string.mojo`, `algorithms/simple/tests/{test_indicator,test_string_indicator,test_reference_edges}.mojo`. |
| Indicator `fit`, `transform`, `fit_transform`, `features_`, `n_features_in_`, `feature_names_in_`, `get_feature_names_out` | Owned Boolean output and `List[Int]` fitted indices. Supports numeric Float32/64 and integer arrays, strings, typed categorical lists, and Float32/64-backed heterogeneous tables. Raw string columns in a numeric indicator's table are observed, while string sentinel detection uses `StringMissingIndicator`. For tables containing categorical columns the numeric indicator requires the missing tag. Numeric table values are cast to the selected float, so large integer sentinel comparisons may round. | `_indicator.mojo`, `_string.mojo`, `algorithms/simple/tests/parity.py`, `algorithms/simple/tests/integration/{categorical_indicator,labeled_indicator}{.mojo,_parity.py}`. |
| `KNNImputer` constructor | `missing_values` (NaN or typed finite marker), `n_neighbors=5`, `weights="uniform"` (distance and callable also available), `metric="nan_euclidean"` (or native callable), `copy=True`, `add_indicator=False`, `keep_empty_features=False`. Callbacks use typed metric/weight traits, normalized NaNs and sorted per-receiver distances. Equal-distance donor selection is earliest fitted row. Float32 native distances avoid reference norm-expansion cancellation and may give different weighted fills. | `algorithms/knn/src/moxie/impute/_knn.mojo`, `algorithms/knn/tests/{test_knn.mojo,parity.py}`, [numeric and callback contract](../families/impute/algorithms/knn/docs/api.md). |
| KNN `fit`, `transform`, `fit_transform`, `indicator_`, `n_features_in_`, `feature_names_in_`, `get_feature_names_out` | Float32/64 arrays and numeric tables; concrete Float64 methods promote integers and Booleans before masking. Generic composition uses the selected floating array type. `fit_named` accepts integer and Boolean arrays through the same Float64 promotion and stores names for replay. Floating fit and replay types must otherwise match because the metric, training snapshot and output share the estimator's dtype. The pinned name list excludes fit-empty columns even when the values retain them. Native table output names the retained columns. Owned transform and explicit floating in-place follow the same shape restrictions as SimpleImputer. Callback errors during in-place replay can leave earlier writes. | `_knn.mojo`, `algorithms/knn/tests/{test_knn.mojo,parity.py}`. |
| `IterativeImputer` constructor | `estimator=None` selects BayesianRidge, or supply a typed native regressor. Supports typed `missing_values`, `sample_posterior=False`, `max_iter=10`, `tol=1e-3`, `n_nearest_features=None`, `initial_strategy="mean"` (also median, most_frequent, constant), `fill_value=None`, `imputation_order="ascending"` (also descending, roman, arabic, random), `skip_complete=False`, `min_value=-inf`, `max_value=inf`, `verbose=0`, `random_state=None`, `add_indicator=False`, `keep_empty_features=False`. `IterativeBound` types scalar/vector bounds. Custom posterior regressors implement `IterativePosteriorRegressor.predict_std`. RNG snapshots are owned; verbose events omit elapsed times. | `algorithms/iterative/src/moxie/impute/_iterative.mojo`, `algorithms/iterative/tests/{parity.py,test_iterative.mojo}`, `algorithms/iterative/tests/integration/pipeline.mojo`. |
| Iterative `fit`, `transform`, `fit_transform`, `get_feature_names_out` | Fits in the selected order with correlation-based predictor sampling, clipping and deterministic stopping or posterior draws. Replay uses fitted regressors without refitting. Dense Float32/64, numeric named tables and promoted integer/Boolean arrays through concrete Float64 overloads. Generic calls still use the selected floating array. | `_iterative.mojo`, `algorithms/iterative/tests/{test_iterative.mojo,parity.py,labeled_output_parity.py}`, `algorithms/iterative/tests/integration/labeled_output.mojo`. |
| Iterative fitted attributes | `initial_imputer_`, `imputation_sequence_`, `n_iter_`, `n_features_with_missing_`, `n_features_in_`, `feature_names_in_`, `indicator_`, `random_state_`. The sequence owns each regressor. The RNG field is the end-of-fit snapshot; `get_random_state()` produces an owned current snapshot. The zero-round native object uses zero as the count before any feature order is computed. | `_iterative.mojo`, `algorithms/iterative/tests/{test_iterative.mojo,parity.py}`. |
| Estimator lifecycle | Fitting mutates in place. Traits use a fluent mutable fit borrow and typed parameter records with keyword updates where provided. `get_params`, `set_params`, `__sklearn_clone__` and `__sklearn_is_fitted__` follow the native lifecycle; parameter updates clear learned state. Call-time errors are Mojo errors with descriptive prefixes. Dynamic reflection and Python nested-key updates require a different configuration interface. | [Shared interfaces](../docs/interfaces.md), `tests/test_public_api.mojo`, `algorithms/simple/tests/test_lifecycle.mojo`, `algorithms/knn/tests/test_knn.mojo`, `algorithms/iterative/tests/test_iterative.mojo`. |
| `set_output`, `transform_output`, `fit_transform_output` | For the four estimators and string/integer variants where documented, `"default"` and `"table"` select native output via typed variants. Statically typed methods retain their return types. Named tables use positional rows and enforce unique names. Categorical stages expose fixed-return list/table methods. pandas/Polars containers and index propagation need shared container integration. | `algorithms/simple/tests/integration/labeled_{output,integer,string,indicator}_parity.py`, `algorithms/knn/tests/parity.py`, `algorithms/iterative/tests/{labeled_output,pipeline_output}_parity.py`. |
| `get_metadata_routing` | Partial. Iterative routes typed fit weights to requesting leaves and nested routers. Its leaf request snapshot and list of configured fit requests are native APIs. Other imputers have no routing method. Python's general request graph and arbitrary kwargs are outside the shared contract. | `_iterative.mojo`, `algorithms/iterative/tests/fit_metadata_parity.py`, `algorithms/iterative/tests/integration/fit_metadata.mojo`. |
| Experimental opt-in, sparse and external containers | Both Moxie and the pinned sklearn expose IterativeImputer by direct import. The pin's legacy opt-in is a warning-only compatibility shim with no Mojo analogue. Sparse SimpleImputer and MissingIndicator are deferred, while the reference KNN and iterative inputs are themselves dense. Pandas nullable markers, arbitrary object cells, Python bindings and serialization require representation/schema owners. No family opts into model schemas. | `src/moxie/impute/__init__.mojo`, `EXPORTS.json`, [dense scope](../families/impute/docs/scope.md), [categorical contract](../docs/categorical.md). |

`Imputer` is the native trait in `src/moxie/impute/_base.mojo`, exercised by
`tests/test_contracts.mojo` and `tests/test_capabilities.mojo`. The live manifest
exports `IterativePosteriorRegressor` alongside `IterativeImputer`,
`IterativeBound` and `IterativeParams`. The closure aligned the family source
initializer and `EXPORTS.json` with that manifest. The downstream
posterior-regressor driver compiled with the source initializer and exercised
the trait.

## Known failure after a labeled fit

A native table requires unique column names. A two-column table named
`age` and `missingindicator_age` with a missing cell in `age` creates a
duplicate when `add_indicator=True`. A focused probe reproduced this for
`SimpleImputer`, `KNNImputer` and zero-round `IterativeImputer`.
`fit_transform_table` raises the duplicate-name error after replacing the
prior fit. Until the family validates the prospective labeled schema before
publishing fitted state, choose input names that cannot collide with the
generated indicators. Add a regression test that fits first, triggers the
collision and verifies that the earlier fitted state is still usable.

## Tracker #6

| Part | Disposition | Remaining work and owner |
| --- | --- | --- |
| 1. IterativeImputer | Implemented for dense native inputs with the typed regressor decision. The core parity runner and the k-NN, forest, and Nystroem + Ridge drivers cover distinct routes. The two impute gallery notebooks now contain comparisons. See `algorithms/iterative/tests/{parity,knn_regressor_parity,random_forest_parity,nystroem_ridge_parity}.py` and `notebooks/impute/plot_iterative_imputer_variants_comparison.ipynb` (repository root). | Keep the ill-conditioned unscaled 17-row Float32 Nystroem + Ridge fixture open. The current rerun diverged in both fills and rounds. Earlier isolation also reproduced the gap with matching basis Gram values. The tracked parity uses a full-rank Float32 case, a duplicate-basis Float32 case and the 17-row unscaled case in Float64. Kernel-approximation and linear-model owners should compare SVD bases and Ridge solutions on the failing fixture before tightening the integration contract. The cited release-highlight example sits outside the family's focused checks. The iterative variants notebook needs California housing data, so its gallery-wide fold scores remain historical. The native regressor drivers exercise those combinations on local fixtures. |
| 2. Float64 imputer → forest | Resolved with explicit `RandomForestRegressor[DType.float64]`. The public alias in root `src/moxie/ensemble/_forest.mojo` defaults to Float32. The Float64 specialization converts features internally for tree computation. Root `notebooks/impute/plot_missing_values.ipynb` exercises constant, mean, KNN and iterative imputers in forest CV and `families/ensemble/tests/test_public_forests.mojo` checks the Float64 forest. | The notebook's fold-score checks passed again with the pinned compiled tree oracle. The inspection gallery would require a dedicated inspection-owner integration run. |
| 3. Object and categorical columns | Partial. Named string and numeric categorical paths, mixed string/integer-zero output, separate string indicator and heterogeneous table masking are present. Root `tests/compose/columns/mixed_categorical_impute.mojo` exercises the typed imputer → encoder composition. | The shared categorical contract collapses NaN and missing tags and enforces a single cell domain per column. Specify a shared mixed-cell representation with distinguishable sentinels, then add matching SimpleImputer and indicator parity over object arrays, including `pd.NA`. Recheck the mixed-types and inspection gallery routes once that contract exists. |
| 4. Sparse input and output | Maintainer-deferred. `MissingIndicator(sparse=True)` raises. Sparse SimpleImputer input has no storage/dispatch. | Continue in `../moxie-sparsity/sources/pr-06.md` when the shared sparse backend is in scope. |
| 5. KNN integer input | Resolved. `61298696` adapted the tracker’s `8afbca1` with pre-cast validation and wider signed/unsigned and stride checks. Current `_knn.mojo`, `algorithms/knn/tests/test_knn.mojo` and `algorithms/knn/tests/parity.py` cover the implementation, including named input. | The narrower historical patch has no unique work to import. Concrete Boolean promotion is also present. |
| 6. Hand-written CV adapter | Resolved for the tracked imputer pipelines. The same gallery notebook uses `DenseSupervisedAdapter` plus `NegMeanSquaredError` on concrete pipeline types, without an application-defined adapter or `rebind`. The implementations are in root `families/model_selection/algorithms/validation/src/moxie/model_selection/_validation.mojo` and `families/model_selection/algorithms/search/src/moxie/model_selection/_search.mojo`. | The notebook's native CV cells and comparisons passed in the scoped rerun. The adapter remains an explicit compile-time choice. |
| 7. Drop-in adaptations | Numeric typed statistics getter, floating in-place transforms, pinned inverse bounds errors, mixed-zero string result, native fit warnings, table output and typed iterative routing are on main. Existing coverage includes `algorithms/iterative/tests/{fit_metadata,pipeline_output}_parity.py` and root `tests/compose/columns/mixed_categorical_impute.mojo`. | Defaults still use owned output and native tables. Intermediate labels are not forwarded through arbitrary typed Pipeline steps because those steps exchange their declared dense values. Add composition-owner contracts and tests for name propagation and further labeled/routed combinations before claiming them. Default BayesianRidge has no fit request provider; add the request contract at its owner. The pinned iterative route forwards weights unchanged per feature, so a regressor requiring one weight per observed training row can still reject them. |

## Validation and PRs

- Local reruns used Mojo 1.0.0, MAX 26.5.0 and the existing locked Pixi
  environment. Family assembly read current manifests and sources. The
  differential runners execute estimator bodies from the pinned checkout and
  use the installed sklearn wheel for supporting infrastructure.
- At the audit baseline, `algorithms/simple/tests/parity.py` passed 97
  cases (302 records), `algorithms/simple/tests/string_parity.py` passed 298
  cases (1,186 records), and `algorithms/knn/tests/parity.py` passed 135 cases
  (172 outputs). Simple runners take `--build-dir "$PWD/families/impute/builds"`
  when run from the root after family assembly. KNN compares Float32 values
  to the promoted reference within `3e-6` and Float64 within `3e-12`, as
  documented for cancellation. `algorithms/simple/tests/integer_parity.py`
  passed 456 cases (1,638 records). `algorithms/iterative/tests/parity.py`
  passed 119 cases, including exact RNG-state checks.
- After the fixes, the KNN native contract and 135 differential cases passed
  with 179 outputs, including seven new named array comparisons.
  `algorithms/simple/tests/integration/categorical_numeric_parity.py` passed
  its native assertions, 14 categorical cases, 24 named categorical table
  comparisons, 16 named raw/categorical comparisons, 12 warning comparisons
  and the exact encoder composition check. The posterior-regressor public
  import passed `algorithms/iterative/tests/integration/pipeline.mojo`.
- `tests/test_public_api.mojo`, `algorithms/simple/tests/test_lifecycle.mojo`
  and `algorithms/iterative/tests/test_iterative.mojo` passed native public
  imports, lifecycle, dtype, name and invalid-input checks.
- Current categorical and labeled indicator checks passed four categorical
  comparisons, two new-missing-feature errors and 60 labeled output
  comparisons. `algorithms/simple/tests/integration/labeled_string_parity.py`
  passed 28 table, dense and categorical adapter comparisons.
- The iterative integration drivers passed the labeled output (33 comparisons),
  Pipeline output selection, Float32/64 k-NN regressor, Float64 forest with
  exact fills and seeds, all three supported Nystroem + Ridge fixtures, and
  exact weighted routing for leaf, nested and terminal IterativeImputer stages.
  A focused unscaled 17-row Float32 rerun reproduced the known gap with three
  rounds versus two at the pin, and maximum absolute differences of
  `0.0824680` for training and `0.0732470` for replay.
- The plotting-independent cells from root
  `notebooks/impute/plot_missing_values.ipynb` passed 22 pinned comparisons,
  including all four imputer-to-Float64-forest pipelines and public CV. These
  cells ran with the existing compiled tree oracle and a private assembly of
  the root dependency manifest, with its Snappy asset supplied by the existing
  locked environment. The notebook and visual cells were left untouched.
- The October reference map predated concrete iterative imputation, integer
  KNN and typed native table output. Later delivery reports and the tracked
  integration tests supply historical evidence for the gallery and
  composition routes without a current rerun.
- The supplied open implementation PR list was empty. No PR diff or
  administrative action was pending. The interrupted `moxie-ticket-06`
  checkout was clean and its tip `c9779a93` is an ancestor of the audited
  tree, which has no family diff against that tip. The ignored validation
  artifacts there were read as historical evidence.
