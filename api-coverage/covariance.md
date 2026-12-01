# Covariance API coverage

**Tracker #21.** All 16 exports of `sklearn/covariance/__init__.py` have native
dense implementations. This map uses current Moxie source, audited from
`5e228a03`, and the local scikit-learn oracle
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. Coverage is for CPU
`numojo.NDArray` with static Float32 or Float64. The root
[`DEPENDENCIES.json`](../DEPENDENCIES.json) and
[family exports](../families/covariance/EXPORTS.json) own the assembled surface.
The reference sources are `sklearn/covariance/{_empirical_covariance,_shrunk_covariance,_robust_covariance,_elliptic_envelope,_graph_lasso}.py`.

## Public exports

Each test path in this table is relative to `families/covariance`. “Covered”
means the current tree has an implementation and targeted tests. Reruns and
historical evidence are identified below.

| Public API | Current source | Coverage and Mojo differences | Test paths |
| --- | --- | --- | --- |
| `EmpiricalCovariance` | [`_empirical_covariance.mojo`](../src/moxie/covariance/_empirical_covariance.mojo) | Covered. `store_precision=True`, `assume_centered=False`. Centered Float32 input exposes Float32 fitted arrays even where NumPy promotes to Float64. | `algorithms/empirical/tests/{contracts.mojo,parity.py}` |
| `ShrunkCovariance` | [`_shrunk_covariance_fixed.mojo`](../src/moxie/covariance/_shrunk_covariance_fixed.mojo) | Covered. Adds `shrinkage=0.1` to empirical settings. | `algorithms/shrinkage/tests/{contracts.mojo,parity.py}` |
| `LedoitWolf` | [`_shrunk_covariance_adaptive.mojo`](../src/moxie/covariance/_shrunk_covariance_adaptive.mojo) | Covered. Adds `block_size=1000` and exposes learned `shrinkage_()`. | `algorithms/shrinkage/tests/{contracts.mojo,parity.py}`, `tests/shrinkage_boundaries.py` |
| `OAS` | [`_shrunk_covariance_adaptive.mojo`](../src/moxie/covariance/_shrunk_covariance_adaptive.mojo) | Covered. Empirical settings and learned `shrinkage_()`. Float32 overflow follows reference intermediates subject to backend rounding. | `algorithms/shrinkage/tests/{contracts.mojo,parity.py}`, `tests/shrinkage_boundaries.py` |
| `MinCovDet` | [`_robust_covariance.mojo`](../src/moxie/covariance/_robust_covariance.mojo) | Covered. Adds `support_fraction=None`, `random_state=None`. Raw, corrected and reweighted state, Boolean support masks and squared distances. Tie order and static array dtype differ. | `algorithms/robust/tests/{contracts.mojo,parity.py}` |
| `EllipticEnvelope` | [`_elliptic_envelope.mojo`](../src/moxie/covariance/_elliptic_envelope.mojo) | Covered with typed labels. Adds `contamination=0.1` and `offset_()`. `fit_predict`, `predict` (+1/-1), `decision_function`, `score_samples`, and labeled (optionally weighted) accuracy. Score accepts Int64 vectors and single-column matrices, including strided views. Optional weights are Float64 vectors. | `algorithms/robust/tests/{contracts.mojo,parity.py}`, `tests/test_capabilities.mojo` |
| `GraphicalLasso` | [`_graph_lasso_solver.mojo`](../src/moxie/covariance/_graph_lasso_solver.mojo) | Covered. CD, LARS, precomputed covariance, alpha zero and cost history. Defaults: `alpha=0.01`, `mode="cd"`, `covariance=None`, `tol=1e-4`, `enet_tol=1e-4`, `max_iter=100`, `verbose=False`, Float64 epsilon, `assume_centered=False`. Float64 computation with static array snapshots. | `algorithms/graphical/tests/{contracts.mojo,parity.py,lars_parity.py}`, `tests/singular_boundaries.py` |
| `GraphicalLassoCV` | [`_graph_lasso_cv.mojo`](../src/moxie/covariance/_graph_lasso_cv.mojo) | Covered with typed splits/results. Shared solver defaults plus `alphas=4`, `n_refinements=4`, `cv=None` (five folds), `n_jobs=None`. `AlphaGrid` accepts a count or explicit Float64 list. Materialize custom CV as `List[IndexSplit]` for `fit(X, splits=...)`. `alpha_()` and `cv_results_()` report sorted candidates and an appended, reporting-only alpha-zero baseline. | `algorithms/graphical/tests/{cv_contracts.mojo,cv_parity.py,lars_parity.py}` |
| `empirical_covariance` | [`_empirical_covariance.mojo`](../src/moxie/covariance/_empirical_covariance.mojo) | Covered. Divisor n, rank-1 input denotes one sample, matrix output keeps input dtype. | `algorithms/empirical/tests/{contracts.mojo,parity.py}` |
| `shrunk_covariance` | [`_empirical_covariance.mojo`](../src/moxie/covariance/_empirical_covariance.mojo) | Covered. `shrinkage=0.1` and square trailing axes, including batches. | `algorithms/{empirical,shrinkage}/tests/{contracts.mojo,parity.py}` |
| `ledoit_wolf` | [`_shrunk_covariance_adaptive.mojo`](../src/moxie/covariance/_shrunk_covariance_adaptive.mojo) | Covered. Returns `Tuple[NDArray[dtype], Float64]` and accepts `assume_centered` and `block_size`. | `algorithms/shrinkage/tests/{contracts.mojo,parity.py}` |
| `ledoit_wolf_shrinkage` | [`_shrunk_covariance_adaptive.mojo`](../src/moxie/covariance/_shrunk_covariance_adaptive.mojo) | Covered. Returns the Float64 coefficient with the same options. | `algorithms/shrinkage/tests/{contracts.mojo,parity.py}` |
| `oas` | [`_shrunk_covariance_adaptive.mojo`](../src/moxie/covariance/_shrunk_covariance_adaptive.mojo) | Covered. Returns `Tuple[NDArray[dtype], Float64]` and accepts `assume_centered`. | `algorithms/shrinkage/tests/{contracts.mojo,parity.py}` |
| `log_likelihood` | [`_empirical_covariance.mojo`](../src/moxie/covariance/_empirical_covariance.mojo) | Partial shape parity. Supports broadcastable rank-2 operands with square precision. NumPy's vector and higher-rank broadcasting is outside the native matrix contract. | `tests/{test_likelihood.py,singular_boundaries.py}`, `algorithms/empirical/tests/parity.py` |
| `fast_mcd` | [`_robust_covariance.mojo`](../src/moxie/covariance/_robust_covariance.mojo) | Covered with a typed `FastMCDResult` and a seed or caller-owned native `RandomState`. Optional native callback accepts uncentered Float64 support rows and returns a finite square Float64 covariance. The reference's one-feature path bypasses the callback. | `algorithms/robust/tests/{contracts.mojo,parity.py}` |
| `graphical_lasso` | [`_graph_lasso_solver.mojo`](../src/moxie/covariance/_graph_lasso_solver.mojo) | Covered with `GraphicalLassoResult`. Both modes return Float64 matrices and always include costs and iteration count in place of flag-dependent tuple arity. | `algorithms/graphical/tests/{contracts.mojo,parity.py,lars_parity.py}`, `tests/singular_boundaries.py` |

All estimators expose owned array snapshots through `location_()`,
`covariance_()` and `precision_()`, plus `n_features_in_()`.
`precision_()` is optional for the shared covariance storage. Graphical
solver fits always supply precision.
`get_precision()` recomputes when a cache is absent, even after a parameter-only
switch to `store_precision=True`. All provide `mahalanobis` and `error_norm`.
The latter requires equal matrix shapes. All except EllipticEnvelope use
mean Gaussian log-likelihood for `score`. Both robust estimators expose
`correct_covariance`, `reweight_covariance`, `raw_location_()`,
`raw_covariance_()`, `raw_support_()`, `support_()` and `dist_()`.
Graphical estimators expose `costs_()` and `n_iter_()`. CV results use an
`(n_candidates, n_splits)` split-score matrix and three vectors instead of
Python dict keys. See [family API](../families/covariance/docs/api-surface.md).

All eight support typed `get_params(deep=True)`, complete record updates and
keyword partial updates, including explicit `None` resets for nullable
options. `fit` and `set_params` return mutable borrows, `clone` copies
configuration into an unfitted estimator, and ordinary successful refits
replace state. Errors carry category prefixes and warnings use stderr.
`tests/{test_public,test_params,test_fluent,test_capabilities}.mojo` and
`tests/params_parity.py` exercise these contracts.

| Mojo-only public exports | Source and evidence |
| --- | --- |
| `CovarianceEstimator`, `RobustCovarianceDetector` | Shared scoring and estimator capabilities in [`_base.mojo`](../src/moxie/covariance/_base.mojo). Generic consumer contracts in `tests/{test_family,test_capabilities}.mojo`. |
| `EmpiricalCovarianceSchema`, `ShrunkCovarianceSchema`, `LedoitWolfSchema`, `OASSchema`, `MinCovDetSchema`, `EllipticEnvelopeSchema`, `GraphicalLassoSchema`, `GraphicalLassoCVSchema` | Typed versioned persistence in [`_serialization.mojo`](../src/moxie/covariance/_serialization.mojo). Round trips, malformed archives and restored inference in `tests/{test_serialization.mojo,serialization_parity.py}`. See tracker part 4. |

## Tracker disposition

| Part | Disposition against the current tree | Specific evidence and remaining work |
| --- | --- | --- |
| 1. Pipeline finals | Integrated in `8899da20`. Optional-target pipeline forwards EllipticEnvelope prediction, training labels, decision values and per-sample scores, and LedoitWolf target-free score. | The prefix receives `None` when target types differ. Labeled EllipticEnvelope accuracy requires the final estimator on transformed rows because the optional-target pipeline forwards target-free scoring. The Pipeline owner can add and test a labeled-score capability. [Pipeline factory](../src/moxie/_pipeline_api.mojo), [native contract](../tests/pipeline/test_unsupervised_pipeline.mojo), [Mahalanobis notebook](../notebooks/covariance/plot_mahalanobis_distances.ipynb). |
| 2. Build blocker | Covariance's locked Mojo 1.0 assembly uses the released precompiled Snappy package, as in `4b4a29a9` and `662c1dfe`. | [Shared codec contract](../docs/serialization.md#optional-compression), [family checker](../families/covariance/tools/check.py). Mojo 1.2 has an incompatible precompiled codec format. Whole-root acceptance remains with #20 part 1 and is outside this scoped run. |
| 3. Search and cross-validation | Integrated in `a079f89f`. `cross_val_score(estimator, X)` supports the dense unsupervised scorer. Search uses `DenseUnsupervisedSearchAdapter`, a typed parameter applier and `fit(X, None)`. | [Adapter](../families/model_selection/algorithms/search/src/moxie/model_selection/_search.mojo), [validation](../families/model_selection/algorithms/validation/src/moxie/model_selection/_validation.mojo), [search notebook](../notebooks/covariance/plot_covariance_estimation.ipynb). No private row selector or dummy target is needed. A literal dynamic sklearn parameter grid remains outside the typed adapter contract, owned by model selection. |
| 4. Persistence | Integrated in `4cd24914`, `ef3f109e` and `90bb6f00`. All eight experimental schemas restore fitted or unfitted state without refit in both dtypes. | [Schemas](../src/moxie/covariance/_serialization.mojo), [contracts](../families/covariance/tests/test_serialization.mojo), [restored inference parity](../families/covariance/tests/serialization_parity.py). Exact schema/dtype is explicit. Caller RNG streams stay with callers. Python pickle interoperability and arbitrary composed-model persistence are outside the format contract. |
| 5. Parallel CV | Integrated in `646ba873`, documented in `0d37ef75`. Native MAX CPU workers preserve fold order and warm-start order. Negative `n_jobs` counts back from logical cores, and zero raises. | Baseline and final refit are serial. Joblib backends and context settings are Python runtime controls. [Fold paths](../src/moxie/covariance/_graph_lasso_cv.mojo), [CV contracts](../families/covariance/algorithms/graphical/tests/cv_contracts.mojo), [CD/LARS comparisons](../families/covariance/algorithms/graphical/tests/cv_parity.py). |
| 6. Custom FastMCD covariance | Integrated in `782d2598`. Native functions and closures are supported for both RNG overloads. | [Implementation](../src/moxie/covariance/_robust_covariance.mojo), [robust contracts](../families/covariance/algorithms/robust/tests/contracts.mojo), [pinned comparisons](../families/covariance/algorithms/robust/tests/parity.py). Python callables and dynamic array protocols are outside the Mojo runtime contract. |
| 7. Shared language and ecosystem adaptations | Documented. Dense datatypes, typed configuration/state, native RNG, diagnostics and return records apply throughout. | [Family parity notes](../families/covariance/docs/parity.md#limits-callers-must-retain), [Mojo estimator contract](../docs/interfaces.md#explicit-mojo-differences). Remaining concrete work appears below. |

The supplied open implementation PR list was empty. There are no PR diffs to
salvage or unresolved implementation PRs to hand off. The prior
`moxie-ticket-21` worktree was clean at `0d37ef75`, already an ancestor
of the audited tree. Its ignored binaries, logs and notebook copies are
historical evidence. No interrupted source change was found.

## Remaining limits and follow-ups

- **Feature names and input protocols.** Covariance accepts homogeneous
  NDArrays. Pandas/array-API dispatch, `feature_names_in_` and Python array
  coercion need a new input contract. A native named-input extension can
  begin with numeric `ColumnTable` binding and fit/inference column checks.
  Sparse estimators need a sparse input and kernel contract. Graphical precision
  uses dense storage for its sparse entries. Python reflection, full sklearn
  tags and warning/exception objects need a binding or shared capability
  contract. Cover any extensions with named and positional inputs or
  capability-specific fixtures.
- **Metadata.** `GraphicalLassoCV.fit(**params)` and
  `get_metadata_routing` are absent because the native API accepts folds
  by index. For grouped CV callers can materialize splits first. A future
  typed splitter overload should define the routing contract with model
  selection and compare group-sensitive folds and baseline scores.
  EllipticEnvelope accepts explicit score weights. A `set_score_request`
  extension for optional-target pipelines depends on the labeled-score
  capability in part 1.
- **Array shapes and dtype.** Error norms reject broadcasting and
  likelihood requires matrices. To extend either, define the accepted rank
  and stride rules and add pinned broadcast/shape fixtures before widening
  the contract. Learned Float32 arrays use static storage, including when
  upstream promotes an empirical or robust estimate. Preserve the Float64
  internal inference paths when testing additional cases. NumPy's implicit
  global RNG stream is replaced by local entropy for `None`. Pass a seed
  or native `RandomState` for repeatability.
- **Numerical edges.** FastMCD exact ties can change support because NumPy
  partition and sort order are unstable. Original-dtype Float32 CD can fail
  in sklearn's Cython kernel while native Float64 computation succeeds.
  Widened reference runs are conditional comparisons. For ill-conditioned
  matrices, inverse rounding, determinant sign and likelihood can differ.
  Alpha-zero reporting in CV inherits the singular-score difference. Use the
  same-matrix probes in [`singular_boundaries.py`](../families/covariance/tests/singular_boundaries.py)
  before changing backends. Empty or zero-off-diagonal automatic CV grids fail
  explicitly, while an explicit one-point grid is supported despite the
  reference's indexing failure. The CD/LARS test tolerances and exceptions are
  in [`cv_parity.py`](../families/covariance/algorithms/graphical/tests/cv_parity.py).

## Finalization changes

- `8b5e1bc7` validates explicit alphas before publishing location and feature
  count, preserving native inference after a rejected refit. Pinned sklearn
  rejects those same inputs after publishing location and feature count.
  The contract covers failed first fit, feature-changing failed refit, clone
  and successful recovery.
- `dd8d6d6c` accepts single-column EllipticEnvelope targets for accuracy.
  Pinned scoring parity covers negative row strides and explicit weights.
  The native contract also tests rejection of multi-column and row-vector
  targets.

## Validation provenance

Current source, exports, the local oracle revision, and delivery ancestry
were checked for this map. The finalization run uses Mojo 1.0.0 `ed45d567`,
MAX 26.5.0 and the existing locked Pixi environment. The detached worktree
required copying only the exact installed Snappy artifact into its ignored
manifest-relative path. No codec sources or dependency manifests changed.

Historical only: the October family audit reported 102 cases, 2,889
comparisons and 38 observations (28 Float32 reference CD failures and 10
singular or ill-conditioned differences). The original three notebooks
reported 92 passes, six adaptations and one gap before the pipeline and
search deliveries. November delivery reports `21-008`, `21-010` and
`21-011` record replacement composition cells, 376 restored-inference
comparisons, 2,721 graphical CV comparisons plus 2,880 bitwise worker
comparisons, and 8,800 robust comparisons including 200 callback checks.
Those counts describe the delivery snapshots.

### Scoped reruns

The reruns assembled the live root manifest and compiled both changed modules
through their consumer entry points with `mojo build -O3 --fp-mode=contract=off`.
Python parity ran with one OpenBLAS and one OpenMP thread. The family oracle
loader executes the pinned covariance source with a scikit-learn 1.9.1 support
wheel for compiled infrastructure. Per-suite tolerances and reference
adaptations are recorded in the parity scripts.

- `families/covariance/tests/{test_public,test_family,test_capabilities,test_params,test_fluent}.mojo`
  and `tests/pipeline/test_unsupervised_pipeline.mojo` passed. The scoped
  serialization command also checked the complete export manifest.
- `algorithms/graphical/tests/cv_contracts.mojo` passed in both dtypes.
  `cv_parity.py` and its `main("lars")` entry point passed 1,332 CD and 1,413
  LARS comparisons, including explicit-alpha rejection, and 2,880 bitwise
  one-worker versus two-worker checks. The recorded Float64 oracle fallbacks,
  one-point grid comparison and singular reporting-baseline exclusions still
  apply.
- `algorithms/robust/tests/contracts.mojo` and `parity.py` passed in both
  dtypes. The latter passed 8,850 comparisons across 50 cases, including 50
  exact weighted single-column accuracy comparisons and 200 custom FastMCD
  comparisons. Tie normalization remains enabled in this suite.
- `python families/covariance/tools/check.py serialization` passed round
  trips, invalid-archive checks and 376 pinned restored-inference comparisons
  on the final sources.
- Executed the tracked `shrinkage_search` notebook Mojo cell against pinned
  covariance estimators and pinned KFold. The 150 grid-fold scores, 20
  direct CV scores, winning index and refitted score passed at the notebook
  tolerances. The `covariance_pipelines` cell passed exact training labels
  (125) and grid predictions (10,000), decision values and held-out score
  with pinned covariance estimators and support-wheel pipeline/scaler
  classes. The composition rerun used the existing notebook I/O helper and
  fixed query bounds without rendering the notebooks.

The whole-root build, full notebooks, remaining estimator parity suites
and strict numerical audit were outside these scoped reruns. Rerun the
commands in the [family validation guide](../families/covariance/docs/parity.md#reproducible-gates-and-observations)
for broader acceptance. Tracker #21 can close with the recorded owner follow-ups.
