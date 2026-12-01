# Dummy API coverage

Source audit starts at Moxie `b0414b5a`. The reference is local scikit-learn
1.10.dev0 at `4358542a1bd39af2e7e1cbace8b9fed067473c5b`. The API sources are
`sklearn/dummy.py`, `sklearn/base.py` and `sklearn/utils/_metadata_requests.py`.
Reference behavior comes from `sklearn/tests/test_dummy.py`,
`sklearn/utils/{multiclass,stats,validation}.py` and
`sklearn/metrics/{_classification,_regression}.py`. The two estimator
exports are implemented in [dummy.mojo](../src/moxie/dummy.mojo).
See the [API guide](../docs/dummy/api.md) and [scope](../docs/dummy/scope.md).

Evidence in the tables refers to tracked tests. **C** is
[contracts.mojo](../tests/dummy/contracts.mojo), **D** is
[dtypes.mojo](../tests/dummy/dtypes.mojo), **P** is
[parity.py](../tests/dummy/parity.py) with [probe.mojo](../tests/dummy/probe.mojo)
and [oracle.py](../tests/dummy/oracle.py), and **S** is
[serialization.mojo](../tests/dummy/serialization.mojo). See
[validation](#validation) for rerun status.

## DummyClassifier

| Reference API | Coverage and Mojo behavior | Implementation and evidence |
| --- | --- | --- |
| `DummyClassifier(strategy="prior", random_state=None, constant=None)` | Adapted. All five strategies. Compile-time Float32/Float64 selects the feature and weight dtype. `multioutput=True` selects nested outputs and retains that layout for one target column. | `DummyClassifier.__init__`, `_fit`, C/D/P. |
| `random_state` | Adapted. Integer seeds create a fresh MT19937 stream per call. `None` uses Moxie's shared process stream under an exclusive lease. Pass a mutable native `RandomState` to an inference or score overload for an advancing caller-owned stream. The stream is independent of NumPy's global state. | `predict`, `predict_proba`, `predict_log_proba`, `score`, [RNG contract](../shared/random/docs/random.md), C/P. |
| `constant` | Adapted. Scalar int, Float64, string or `Label`, or one `Label` per output. Constant and target column must use the same label kind. The pinned reference's constructor constraint excludes a bare float, although a float inside an array can compare equal to an integer training label. Convert explicitly. | `__init__`, `set_params`, `_fit`, C/P. |
| `fit(X, y, sample_weight=None)` | Adapted for dense numeric X. Flat or rectangular label lists with one homogeneous kind per column. Exact integers, Float64 and UTF-8 strings are supported. Use integer 0/1 for Boolean labels. Weights are a same-dtype vector. Python scalar weights require a filled vector. Fit mutates and returns a borrow. A failed fit preserves learned state. | `fit`, `_fit`, `_weights`, C/D/P. |
| `predict(X)` | Adapted. Returns `List[Label]` or sample-major `List[List[Label]]`. X provides only its sample dimension, so prediction accepts a different input width. | `predict`, `_predict_rows`, C/D/P. |
| `predict_proba(X)` | Implemented for dense targets. Float64 matrices in fitted class order. Prior repeats class priors, most_frequent and constant use one-hot rows, uniform repeats equal probabilities, and stratified samples one-hot rows. | `predict_proba`, `_probability_outputs`, C/D/P. |
| `predict_log_proba(X)` | Implemented for dense targets with the same layout, including negative infinity for zero probabilities. The differential call sequence covers fresh integer seeds, the explicit advancing stream, and the shared advancing stream. C checks full RNG state for the default stream. | `predict_log_proba`, C/P. |
| `score(X, y, sample_weight=None)` | Partial. Weighted accuracy and multilabel subset accuracy for the tested homogeneous label layouts. An empty `Optional[NDArray]` represents Python `X=None`. Continuous and multiclass-multioutput targets raise. Mixed score label kinds lack NumPy promotion and validation. After fitting integer labels, scoring integral floats currently counts them as unequal, and strings count as unequal where the reference raises. Define cross-kind comparison and add pinned cases for both outcomes and irregular multilabel input. | `score`, `_score_rows`, C/P. |
| `classes_`, `n_classes_`, `class_prior_`, `n_outputs_` | Adapted. Sorted classes, first sorted class breaks ties, zero-weight classes retained. Output count is optional before fit. Per-output lists depend on specialization. Native `get_classes()` returns an owned snapshot and checks fitted state. | `_fit`, `get_classes`, C/D/P. |
| `sparse_output_` and sparse features, targets and predictions | Partial. `sparse_output_` is optional before fit and false after dense fit. No sparse target/output path or uniform sparse-to-dense warning. A shared implicit-zero, weighted count, CSC draw and return-container contract is needed first. Array-like X in nonnumeric containers also lacks an input overload. | `_fit`, [sparse negative probe](../tests/dummy/negative/sparse.mojo), [shared RNG scope](../shared/random/docs/scope.md). |

## DummyRegressor

| Reference API | Coverage and Mojo behavior | Implementation and evidence |
| --- | --- | --- |
| `DummyRegressor(strategy="mean", constant=None, quantile=None)` | Adapted. Mean, median, quantile and constant. Float32/Float64 fixed at compile time. Quantile is optional and validated in [0, 1]. Integer input requires explicit float conversion. | `DummyRegressor.__init__`, `_fit`, C/D/P. |
| `constant` | Adapted. Scalar or dense vector, with one value per output. A mismatched single-output length raises during fit, before replacing prior state. The reference can defer this error until predict. Sparse and rank-two constants lack native adapters. Define shape normalization and sparse storage semantics before extending support. | `__init__`, `set_params`, `_fit`, C/P. |
| `fit(X, y, sample_weight=None)` | Adapted. Dense vector or rank-two finite targets, optional X overload, and same-dtype vector weights. The native optional-X overload accepts weighted training and checks weights against y. The pinned weighted path asks X for its sample count and rejects None. Python scalar weights require a filled vector. Signed weights follow reference arithmetic on the tested cases. Empty data, invalid weights and non-finite targets raise. Fit returns a mutable borrow. | `fit`, `_target`, `_weights`, `_fit`, C/D/P. |
| `predict(X, return_std=False)` | Adapted. Ordinary call returns a same-dtype vector for one output or a matrix for multiple outputs. Explicit flag returns `DummyRegressorPrediction` with an Optional Float64 same-shaped zero standard deviation. X supplies the row count. | `predict`, `DummyRegressorPrediction`, C/D/P. |
| `score(X, y, sample_weight=None)` | Implemented for native dense inputs. Uniform-average R² with constant-target handling and NaN for one sample. Optional X represents `X=None`. Native return value carries no Python undefined-metric warning. A common score-warning contract would be needed to surface it. | `score`, C/P. |
| `constant_`, `n_outputs_` | Adapted. Optional before fit, learned values have shape `(1, n_outputs)` and the selected dtype. Changing configured constant does not change predictions until refit. | `_fit`, `predict`, C/D/P/S. |
| Sparse features/targets | Sparse X is unsupported. Fit/predict only accept a dense numeric array or the optional fit input. The reference regressor itself requires dense y. A sparse X overload needs the agreed shape-only sparse input contract. | `fit`, `predict`, [scope](../docs/dummy/scope.md). |

## Shared estimator surface

| Reference API | Coverage and Mojo behavior | Implementation and evidence |
| --- | --- | --- |
| `n_features_in_` | Adapted. Optional feature count, present for rank two or higher. Rank-one fit clears it. Dense feature values are ignored and inference does not validate width. Generic parents query `get_n_features_in()` through `InputFeatureCount`. It raises before fit and when the feature axis is absent. | Both `fit` paths, C/D; upstream `test_dummy_{classifier,regressor}_on_3D_array`. |
| `feature_names_in_` | Unsupported. The dense input has no names. Add a validated labeled input overload and snapshot/reset contract before exposing the attribute. | Both estimator input declarations, [interfaces](../docs/interfaces.md#explicit-mojo-differences). |
| `get_params(deep=True)`, `set_params(**params)` | Adapted. Owned typed `Params` and named partial updates. Use the record or nested Optional to clear an optional field. No dynamic heterogeneous dictionary. Classifier strategy follows the last successful fit, while random_state and classifier constant are read at inference. | `get_params`, `set_params`, `__sklearn_clone__`, C/D/S. |
| `clone`, fitted-state integration | Adapted. `moxie.base.clone` preserves configuration/specialization and drops fitted state. Inference checks fittedness through the shared validation helper. | `__sklearn_clone__`, `__sklearn_is_fitted__`, C/D/S. |
| `set_fit_request`, `set_score_request`, `get_metadata_routing` | Adapted. Both estimators provide independent typed requests using `FitScoreMetadataRequestProvider`. Aliases, standard requests, refusals and unset requests are preserved through clone and schema 2. Native Pipeline takes a typed metadata dictionary. Python configuration switches and arbitrary routing graphs require the Python runtime. | `set_fit_request`, `set_score_request`, `get_metadata_routing`, C/S, [shared routing contract](../docs/interfaces.md#sample-weight-requests). |
| `__sklearn_tags__` | Partial. The native provider reports dense rank-one and rank-two support and required target layout. The single-output classifier specialization reports single output. The shared record has no sparse, poor-score or no-validation field. Additional tags need an owner contract and test fixtures. | [Native tag contract](../docs/interfaces.md#estimator-tags), [family traits](../src/moxie/_dummy_contracts.mojo), C. |
| Rich repr, HTML and Python object/pickle protocols | Unsupported. No Python binding or estimator display protocol for these types. The native schemas provide typed persistence only. | [Interface boundary](../docs/interfaces.md#explicit-mojo-differences), [schema source](../src/moxie/dummy_serialization.mojo), S. |

Native-only additions include `Label`, typed configuration and prediction
records, `get_classes` and the two experimental schemas. Both schema types
support fitted and unfitted state and validate loaded dtype, shape and metadata.
Schema 1 files load with unset requests. Schema 2 appends the two requests.
Global and caller-owned RNG state stay external. No incremental or
transformation API exists upstream or in the port. The native
[incremental negative probe](../tests/dummy/negative/incremental.mojo) checks
that boundary.

## Tracker and implementation PR disposition

Dummy had no original tracking PR, so there are no Dummy tracker parts to
close. No implementation PRs were supplied. There was no
`moxie-ticket-34` checkout or `34-*/result.json` at the supplied paths.

| Related tracker part or historical finding | Disposition against current source |
| --- | --- |
| Cross-family #32 part 6, terminal `regressor__sample_weight` | Integrated for dense typed paths. Pipeline already supported `sample_weight=...` and `fit_params={"regressor__sample_weight": ...}`. Dummy now also exposes fit and score request discovery to the native `metadata` dictionary routes. C tests different fit/score aliases through both estimators. See [weighted Pipeline native test](../tests/pipeline/test_pipeline_weighted_fit.mojo) and [parity](../tests/pipeline/weighted_fit_parity.py). |
| Multiclass #12 part 1, multioutput #13 part 3 | Dense adapters cover the tested tagged-label Dummy paths. See [multiclass binary adapter test](../tests/multiclass/test_binary_adapter.mojo), [multioutput component test](../tests/multioutput/test_classifier_components.mojo) and [string-label test](../tests/multioutput/test_string_labels.mojo). Those composition suites were inspected as source. Arbitrary static layout combinations need a matching typed adapter and fixture. |
| Model-selection #3 part 7c | Dummy remains a baseline in CV/search evidence, alongside production SVC tests. See [model-selection disposition](model_selection.md#tracker-3-disposition). These owner suites were inspected as source. |
| Linear-model #8 parts 1 and 5, earlier notebook gaps | Dense LogisticRegression and shared likelihood ratios now ship. The tracked Dummy notebooks still show the older logistic, metric and fit-routing gaps. Port the cells to the current APIs and rerun their reference comparisons before marking those gallery paths verified. The Poisson/Tweedie estimator examples also depend on the open GLM work. See [linear-model coverage](linear_model.md#tracker-8-parts), [shared metrics coverage](shared_surface.md), and [Dummy notebooks](../notebooks/dummy/). |
| Median rounding and expanded target coverage | Integrated in `6af5a05e`. P checks exact even-length medians and adds integral Float labels, string multioutput rejection for score and multilabel score. Retain the exact assertions where the tested arithmetic matches the oracle. |
| Shared sparse deferral | Open. Storage capability, CSC sampling and composition forwarding have separate owners. Follow the [shared request](../COMMON-FAMILY-REQUIREMENTS.md) and [Dummy scope](../docs/dummy/scope.md) before introducing sparse behavior. |

## Validation

The baseline at `b0414b5a` passed the three native contract programs, the
example, both negative compile probes and 2,396 pinned-source cases. The
earlier report's 2,396 cases and the executed notebooks from `1a4e8f07` are
historical evidence.

The final scoped run assembled current sources using the existing locked Pixi
environment. It built C/D/S, the parity probe and `examples/dummy.mojo` with
Mojo 1.0.0, `-O3 --fp-mode=contract=off`. C/D/S, the example and both intended
negative compilations passed. `tests/dummy/parity.py` passed 2,396 cases
against the clean pinned oracle, now comparing log probabilities for all three
RNG modes. Tolerances are 2e-12 for Float64 and 3e-6 for Float32, with exact
labels, shapes, dtypes and selected median cases.

The separate `tests/pipeline/weighted_fit_parity.py` rerun passed the
direct and named final-step weights, nested weights, invalid inputs and
unweighted refit checks in both dtypes. A focused pinned Dummy/Pipeline
comparison matched the native contract's aliased fit predictions and
standard-key weighted scores for both estimators. Pinned request resolution
also routes a score alias to the correct weight. Pinned `Pipeline.score`
injects `sample_weight=None` and raises for an alias-only terminal request.
The native Pipeline passes the supplied dictionary and supports that alias.

The notebooks and other owners' composition suites were inspected as
historical evidence. Their current gallery and broader integration outcomes
need targeted reruns.
