# Linear model API coverage and tracker #8 disposition

The reference is the checked-out, clean scikit-learn 1.10.dev0 revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. This inventory uses the current
`moxie.linear_model` namespace at `47157e5f` and the reference package's
`__all__`. **30 of 44 reference names are exported.** The October tracker
body counted seven exports. Export availability establishes API presence.
The family still has 14 missing public names and unsupported modes on
exported APIs.

## Public API inventory

Moxie implementation filenames below are relative to
[`src/moxie/linear_model`](../src/moxie/linear_model). Reference filenames
are relative to `../scikit-learn/sklearn/linear_model`. Evidence keys
point to exact native and differential test locations below. “Dense” means
implemented within the shared adaptations and row-specific boundaries.
Every “Missing” row identifies an implementation dependency or work item.

| Public API | Status | Reference → Moxie | Scope, boundary or next implementation step | Evidence |
| --- | --- | --- | --- | --- |
| `ARDRegression` | Missing | `_bayes.py` | Add per-feature precision and active-set pruning, both covariance update regimes, and posterior uncertainty beside BayesianRidge. | — |
| `BayesianRidge` | Dense | `_bayes.py` → `_bayes.mojo` | Single-target weighted empirical Bayes, posterior covariance/evidence and optional predictive standard deviation. | B |
| `ElasticNet` | Dense | `_coordinate_descent.py` → `_coordinate_descent.mojo` | Independent output fits, warm start, positivity, vector weights, cyclic and random residual/Gram updates, static `path`. Supply a Gram to `fit` separately from constructor settings. | C |
| `ElasticNetCV` | Dense | `_coordinate_descent.py` → `_coordinate_cv.mojo` | Single-target alpha/ratio grids, weighted fold MSE, refit, static `path`. | CC |
| `GammaRegressor` | Missing | `_glm/glm.py` | Add positive-target Gamma deviance, log link and GLM scoring/solver dispatch. | — |
| `HuberRegressor` | Missing | `_huber.py` | Add joint coefficient, intercept and positive-scale objective around the available bounded optimizer, plus the fitted outlier mask. | — |
| `Lars` | Dense | `_least_angle.py` → `_lars_estimator.mojo` | Full-path and endpoint fits, optional Gram, independently fitted targets. Path attributes are typed per-target collections. | L |
| `LarsCV` | Dense | `_least_angle.py` → `_lars_cv.mojo` | Fold paths and interpolated residual errors, shared alpha selection and refit on one target. | LC |
| `Lasso` | Dense | `_coordinate_descent.py` → `_coordinate_descent.mojo` | Same independent-output coordinate implementation with fixed ratio 1. Static `path` is available. | C |
| `LassoCV` | Dense | `_coordinate_descent.py` → `_coordinate_cv.mojo` | Single-target alpha grid with fixed ratio 1, weighted fold MSE, refit, static `path`. | CC |
| `LassoLars` | Dense | `_least_angle.py` → `_lars_estimator.mojo` | Lasso-modified full path or endpoint, positivity and optional Gram. | L |
| `LassoLarsCV` | Dense | `_least_angle.py` → `_lars_cv.mojo` | Single-target Lasso fold paths, including positivity, alpha selection and refit. | LC |
| `LassoLarsIC` | Dense | `_least_angle.py` → `_lasso_lars_ic.mojo` | AIC/BIC paths with supplied or estimated noise variance. | LI |
| `LinearRegression` | Dense | `_base.py` → `_least_squares.mojo` | Weighted OLS and NNLS, single/multioutput, rank and singular values for OLS. Scalar fit weights expand. Target solves are sequential; `n_jobs=0` follows the reference's NNLS matrix-target validation. | LS |
| `LogisticRegression` | Dense, partial | `_logistic.py` → `_logistic.mojo`, `_logistic_solver.mojo`, `_linear_loss.mojo`, `_sag.mojo` | All eight solver names within the pinned binary/multinomial and penalty matrix. Solver-specific dtype, condition/fallback, iteration and warning differences are in the child API. Fit/score weight requests work through native pipelines. Feature names, text labels, Python callbacks/warnings and verbose logging remain unavailable through this typed interface. | G |
| `LogisticRegressionCV` | Dense, partial | `_logistic.py` → `_logistic_cv.mojo` | All eight dense solvers, explicit/count C grids, ratio search, refit or averaged folds, modern arrays and a legacy snapshot. Named classification, probability and numeric-label scorers plus a typed callable. The Python scorer/splitter metadata graph has no equivalent here; add typed routing for scorer and splitter arguments before claiming it. The 58 pinned scorer names are represented in the dispatch surface. Score domains remain metric-specific (for example, sample averaging needs multilabel targets). | GC |
| `MultiTaskElasticNet` | Dense | `_coordinate_descent.py` → `_multitask.mojo`, `_cd_fast.mojo` | Weighted block-coordinate updates for matrix targets, cyclic/random selection, warm starts and static paths. | M |
| `MultiTaskElasticNetCV` | Dense | `_coordinate_descent.py` → `_coordinate_cv.mojo` | Matrix targets, alpha/ratio grids and task-averaged weighted validation MSE with refit. Gram and positivity are outside the multi-task solver contract. | CC |
| `MultiTaskLasso` | Dense | `_coordinate_descent.py` → `_multitask.mojo`, `_cd_fast.mojo` | Matrix-target block updates and paths with ratio 1. | M |
| `MultiTaskLassoCV` | Dense | `_coordinate_descent.py` → `_coordinate_cv.mojo` | Matrix-target CV and refit with ratio 1. Same multi-task Gram/positive boundary as ElasticNetCV. | CC |
| `OrthogonalMatchingPursuit` | Dense | `_omp.py` → `_omp_estimator.mojo`, `_omp.mojo` | Direct/Gram mode, count or tolerance, multiple outputs, weighted scoring and per-target early-stop records. | O |
| `OrthogonalMatchingPursuitCV` | Dense | `_omp.py` → `_omp_cv.mojo`, `_omp.mojo` | Single-target held-out path search and full refit. Folds use typed `OMPCV` and can be materialized from a splitter. | O |
| `PassiveAggressiveClassifier` | Missing | `_passive_aggressive.py`, `_stochastic_gradient.py` | Implement the SGD engine and passive-aggressive classifier wrapper with reference deprecation semantics. | — |
| `PassiveAggressiveRegressor` | Missing | `_passive_aggressive.py`, `_stochastic_gradient.py` | Implement the SGD engine and passive-aggressive epsilon-loss wrapper with reference deprecation semantics. | — |
| `Perceptron` | Missing | `_perceptron.py`, `_stochastic_gradient.py` | Reuse the pending SGD classifier engine for perceptron loss, updates and incremental fit. | — |
| `PoissonRegressor` | Missing | `_glm/glm.py` | Add half-Poisson loss, log link, deviance scoring and solver dispatch. Logistic's loss infrastructure covers classification today. | — |
| `QuantileRegressor` | Missing | `_quantile.py` | Needs a native linear-program solver with an explicit feasibility/tolerance contract. The reference invokes SciPy HiGHS. | — |
| `RANSACRegressor` | Missing | `_ransac.py` | Build a typed base-estimator wrapper with seeded subset selection, stopping rules, callbacks and final inlier refit. | — |
| `Ridge` | Dense | `_ridge.py` → `_ridge.mojo`, `_sag.mojo` | Dense Cholesky/SVD/LSQR/CG, positive L-BFGS-B and SAG/SAGA. Keyword updates accept every constructor field, including `copy_X` and `random_state`. | R |
| `RidgeCV` | Dense, partial | `_ridge.py` → `_ridge_cv.mojo`, `_linear_cv.mojo` | SVD/eigen LOO with optional stored results and per-target alphas, plus explicit folds. Named or typed callable regression scoring. Direct weights work; typed arbitrary splitter/scorer metadata forwarding remains open. | RC |
| `RidgeClassifier` | Dense, partial | `_ridge.py` → `_ridge.mojo`, `_ridge_labels.mojo` | Sorted integer-valued numeric or Boolean labels, numeric multilabel indicators, class/sample weights, margins and accuracy. Boolean targets are vectors or single columns because `classes_` uses the label dtype and multilabel class indices can need more than two values. Text labels remain open. | R |
| `RidgeClassifierCV` | Dense, partial | `_ridge.py` → `_ridge_cv.mojo`, `_ridge_labels.mojo` | LOO/explicit folds, class/sample weights, named or typed callable scorers with the available response methods. Supports Boolean vectors and single-column targets in LOO and fold modes. Shares RidgeClassifier's multilabel/text boundary and RidgeCV's metadata boundary. | RC |
| `SGDClassifier` | Missing | `_stochastic_gradient.py`, `_sgd_fast.pyx.tp` | Port plain/averaged SGD, loss and schedule matrix, class/weight handling, early stopping and incremental fit with matching probability availability. | — |
| `SGDOneClassSVM` | Missing | `_stochastic_gradient.py`, `_sgd_fast.pyx.tp` | Port the shared SGD updates and one-class offset/loss/decision contract. | — |
| `SGDRegressor` | Missing | `_stochastic_gradient.py`, `_sgd_fast.pyx.tp` | Port regression losses, schedules, averaging, stopping and incremental fit through the shared SGD engine. | — |
| `TheilSenRegressor` | Missing | `_theil_sen.py` | Add sampled subsample least squares and spatial median, with deterministic seeded subsets. | — |
| `TweedieRegressor` | Missing | `_glm/glm.py` | Add power-specific domains/deviance and identity/log/auto links to the GLM solver surface. | — |
| `enet_path` | Dense | `_coordinate_descent.py` → `_coordinate_descent.mojo`, `_cd_fast.mojo` | Vector residual/Gram and block matrix paths, explicit/automatic grids, cyclic/random selection. Public dense weights are normalized and applied natively, with semantics documented in the child API. | C, M |
| `lars_path` | Dense | `_least_angle.py` → `_least_angle.mojo` | Direct or computed-Gram vector paths, LAR and Lasso methods, typed diagnostics. | L |
| `lars_path_gram` | Dense | `_least_angle.py` → `_least_angle.mojo` | Supplied sufficient statistics, explicit sample count, typed result. | L |
| `lasso_path` | Dense | `_coordinate_descent.py` → `_coordinate_descent.mojo` | `enet_path` specialization with ratio 1, including vector and matrix paths. | C, M |
| `orthogonal_mp` | Dense | `_omp.py` → `_omp.mojo` | Design matrix or computed Gram, count or residual tolerance, independent paths and diagnostics for each target. | O |
| `orthogonal_mp_gram` | Dense | `_omp.py` → `_omp.mojo` | Supplied Gram and target products. Squared target norms are a vector in tolerance mode. | O |
| `ridge_regression` | Dense, partial | `_ridge.py` → `_ridge.mojo`, `_sag.mojo` | Typed result with optional iterations and SAG intercept. `check_input` retains safe validation and `verbose` has no output. Fit weights are optional vectors; add a scalar overload if callers need the Python convenience. | R |

## Evidence locations and shared adaptations

Paths in this table are relative to [`families/linear_model`](../families/linear_model).
Child API documents describe the sampled modes and differential tolerances.
Tests execute native Mojo. The differential scripts load pinned Python
estimators and, where needed, build the local Cython or native reference
kernels. Python and the installed sklearn support utilities are test tooling.

| Key | Child API | Native test and differential test |
| --- | --- | --- |
| B | `algorithms/bayesian/docs/api.md` | `algorithms/bayesian/tests/{contracts.mojo,parity_driver.mojo,parity.py}` |
| C | `algorithms/elastic_net/docs/api.md` | `algorithms/elastic_net/tests/{contracts.mojo,parity_driver.mojo,parity.py}`; `shared/coordinate_engine/tests/{contracts.mojo,parity_driver.mojo,parity.py,rng_oracle.py,rng_probe.mojo}` |
| CC | `algorithms/coordinate_cv/docs/api.md` | `algorithms/coordinate_cv/tests/{contracts.mojo,composition.mojo,parity_driver.mojo,parity.py}` |
| G | `algorithms/logistic/docs/api.md` | `algorithms/logistic/tests/{contracts.mojo,composition.mojo,parity_driver.mojo,parity.py}` |
| GC | `algorithms/logistic_cv/docs/api.md` | `algorithms/logistic_cv/tests/{cross_validation.mojo,cross_validation_parity.py,custom_scoring.mojo,composition.mojo,boolean_composition.mojo}` |
| L | `algorithms/lars/docs/api.md` | `algorithms/lars/tests/{gram.mojo,estimators.mojo,composition.mojo,parity.py,estimator_parity.py}` |
| LC | `algorithms/lars/docs/api.md` | `algorithms/lars/tests/{cross_validation.mojo,cross_validation_composition.mojo,cross_validation_parity.py}` |
| LI | `algorithms/lars/docs/api.md` | `algorithms/lars/tests/{information_criterion.mojo,information_criterion_composition.mojo,information_criterion_parity.py}` |
| LS | `algorithms/least_squares/docs/api.md` | `algorithms/least_squares/tests/{contracts.mojo,parity_driver.mojo,parity.py}` |
| M | `algorithms/multitask/docs/api.md` | `algorithms/multitask/tests/{contracts.mojo,composition.mojo,parity_driver.mojo,parity.py}` |
| O | `algorithms/omp/docs/api.md` | `algorithms/omp/tests/{contracts.mojo,parity_driver.mojo,parity.py}` |
| R | `algorithms/ridge/docs/api.md` | `algorithms/ridge/tests/{contracts.mojo,parity_driver.mojo,parity.py}` |
| RC | `algorithms/ridge_cv/docs/api.md` | `algorithms/ridge_cv/tests/{contracts.mojo,callable_scorer.mojo,composition.mojo,parity_driver.mojo,parity.py}` |

- Numeric inputs are positional NuMojo Float32/Float64 arrays with compile-time
  dtype. The shared dense owner provides no sparse storage ABI. CSR/CSC
  solver branches, sparse coefficient fields and `sparsify`/`densify` remain
  deferred until a sparse contract is available. Named data-frame inputs
  and `feature_names_in_` need a typed label-preserving input surface.
- `fit` and `set_params` return mutable borrows. Parameter records preserve
  types and give callers an explicit way to clear optionals. Unfitted
  clones preserve configuration. Fit replaces state on success, and contract
  tests check failure-state preservation. Additional family evidence is
  `tests/{test_contracts.mojo,test_linear_base.mojo,test_fluent.mojo,test_composition.mojo}`.
- Input arrays are preserved even when copy flags are false. Some flags have
  typed replacements because Mojo has fixed inputs/outputs. Examples
  include `LinearCV` or `OMPCV` split configuration, separate precomputed
  Gram arrays, an OMP result that always includes iteration counts, and
  `legacy_attributes()` on logistic CV. Intercepts generally remain arrays
  even for one output. Coordinate fit exposes `converged_` and OMP exposes
  `premature_`; LARS stores fit warnings. The Python warning filter and
  dynamic kwargs have no equivalent in these interfaces.
- Weight contracts are estimator-specific. In particular coordinate fits
  reject negative weights and weighted paths normalize before solving.
  Most estimators still need native metadata request providers for routed
  pipeline fit/score. The main logistic estimator already has them.
- Use the child API and native test when interpreting output axes, dtype
  rounding, diagnostics and error semantics. Examples include BayesianRidge's
  typed `predict_std`, rank-preserving LinearRegression, Ridge's raveled
  single-column target, and independent OMP path lengths.

## Tracker #8 parts

The original PR body is for the October snapshot. The November delivery reports
(`output/ticket-run-20261125/08-*/result.json`) describe incremental slices,
typically marked “partial” at the whole-tracker level. Their validation is
historical evidence. Entries below describe the current source and distinguish
dense implementation from remaining acceptance work.

| Part | Disposition and current evidence | Follow-up |
| --- | --- | --- |
| 1. LogisticRegression / LogisticRegressionCV | Dense estimators, child checks, eight solver names, Boolean labels and ordinary logistic weight routing are integrated. See G/GC and `notebooks/linear_model/plot_logistic_multinomial.ipynb`. Native logistic regression is used in the [mixed-column pipeline](../notebooks/compose/plot_column_transformer_mixed_types.ipynb), [digits search](../notebooks/cross_family/plot_digits_pipe.ipynb), [digits RFE](../notebooks/feature_selection/plot_rfe_digits.ipynb), [frozen estimator](../notebooks/frozen/plot_frozen_examples.ipynb) and [calibration curve](../notebooks/naive_bayes/plot_calibration_curve.ipynb) notebooks. | Add typed scorer/splitter routing for CV and string labels. The gallery notebooks were inspected as source; this pass validates the scoped native composition instead of executing the notebook harness. |
| 2. RidgeCV / RidgeClassifierCV | Dense LOO and explicit-fold modes, named and callable scoring, result arrays and refit are integrated. RC replaces the historical placeholder. `notebooks/compose/plot_transformed_target.ipynb` now uses native RidgeCV. | Extend typed routing for CV scorer/splitter metadata and add reference cases for those interactions when the owner contract exists. |
| 3. Coordinate paths and CV | Both paths, static path methods, LassoCV/ElasticNetCV and both multi-task CV estimators are integrated. C/CC/M cover single and multi-task targets. | Keep the held-out loss tolerance on the wide Float32 Gram fixture explicit. Examine the native Gram coefficient discrepancy on the same prepared data before tightening it. |
| 4. SGD, Perceptron, passive-aggressive | Shared `moxie.utils._random` is available and consumed by the coordinate and average-gradient engines. `shared/sgd_engine/tests/{rng_probe.mojo,rng_parity.py}` are prerequisites. The six public estimators remain missing. | Build plain/averaged SGD, loss/schedule selection and incremental lifecycle, using the existing RNG and differential oracle strategy. SAG/SAGA use a different update rule. |
| 5. GLMs | All three public estimators remain missing. The existing `_linear_loss.mojo` supports logistic objectives. | Extend loss/links, target-domain checks, solvers and deviance scoring for Poisson/Gamma/Tweedie. |
| 6. Robust regressors | All four remain missing. Available dependency primitives cover bounded optimization and seeded RNG. | Implement Huber joint scale, RANSAC typed subestimator trials, Theil–Sen spatial median, then decide the native LP owner/contract for QuantileRegressor. |
| 7. LARS | Both functions and five estimators are integrated with dense active-set paths, endpoint fitting, fold selection and IC. See L/LC/LI. | Sparse support follows the shared storage deferral. No fresh gallery or full estimator matrix rerun in this pass. |
| 8. ARDRegression | Missing from exports and `_bayes.mojo`; the existing Lasso/ElasticNet gallery retains an ARD gap. | Implement feature precisions, pruning and covariance branches; extend B and replace the gallery gap after differential checks. |
| 9. Remaining branches | Random coordinate selection, supplied/computed Gram, complete keyword updates for ElasticNet/Lasso, dense Ridge SAG/SAGA and `ridge_regression(return_intercept=True)` with SAG are integrated. See C/R. | Preserve explicit deviations for Gram fallback and stochastic stopping diagnostics. Ridge's separate keyword omissions were fixed in this pass. |
| 10. OMP and multi-task | All eight names in the tracker part are integrated, including Gram/design functions, OMP CV and both multi-task CV variants. See O/M/CC. | The multi-task child API now links to the CV implementation contract. For sparse input, follow the shared storage deferral. |
| 11. Persistence and labels | No linear model opts into `ModelSchema`. Ridge and logistic classification support Boolean vectors or single columns and integer-valued numeric labels. Explicit class-weight keys are Int, including 0/1 for Boolean classes. | Start opt-in archive work with LinearRegression/Ridge and fitted/unfitted validation. Reuse the shared `StringTarget` and encoder in `shared/labels/docs/labels.md`; the family still needs typed string classifier targets, decoded predictions and class-weight keys. |
| 12. Composition observations | `BaseEstimator.Params` now requires `Copyable & Deinitable` in `src/moxie/base.mojo`. Linear model traits and current typed fold consumers use the shared contract. The old compiler inference crash and generic scorer workaround are historical; candidate/metric score axes belong to model_selection. | Keep compiler and scoring observations with tracker #3. The old concrete adapter crash was not reproduced in this pass; use the generic helper in the OLS/Ridge notebook if needed. |

## Validation and PR reconciliation

- Current inspection checked the reference revision and clean status, named
  imports in the Moxie public namespace, tracked sources and tests, and current
  Git ancestry. The older 7-of-44 claim and the RidgeCV placeholder description
  are stale. `python families/linear_model/tools/coverage.py` verified the
  assembled namespace's 30 exports and all 44 reference names. The mapper now
  accepts the source namespace's multiline imports and returned the same report
  for those and the existing generated single-line imports.
- The root namespace ownership gate passed. The native
  `algorithms/logistic/tests/composition.mojo` passed through that namespace,
  covering eight solver compositions with StandardScaler and independent
  fit/score sample-weight routing in both dtypes. A private copy of the root
  assembly manifest pointed its Snappy binary asset at a private copy from the
  locked environment because the checked-in manifest expects a worktree-local
  environment. Source projects and license assets kept their original paths.
- `python families/linear_model/tools/check.py ridge_cv-test` compiled the
  child contracts and parity driver, then passed both dtype contracts.
  `ridge_cv-parity-only` passed 300 RidgeCV fits, 120 RidgeClassifierCV
  fits, 56 expected rejections and 9,204 explicit leave-one-out refits.
  New cases covered weighted Boolean targets in both selection modes.
- The Ridge child runner built `algorithms/ridge/tests/contracts.mojo`
  and `parity_driver.mojo`, then ran the contracts and `parity.py`.
  Contracts passed and the pinned oracle matched all 197 cases within the
  child tolerances. The fixtures covered the new keyword updates and
  Boolean class weighting. The existing wide Float32 SAG case took 37
  epochs versus 36 in scikit-learn, within the accepted stopping difference.
  Both Ridge runs used the locked Mojo 1.0.0/MAX 26.5.0 environment with
  `-O1 --fp-mode=contract=off`.
- The historical initial checks and notebooks are in
  `output/family-verification/results/linear_model.md`. The November
  reports cover later implementations and overrides. For example, 08-057
  reports 542 logistic fits, 48 input rejections, one expected line-search
  failure and the two-dtype native routing composition. Those numbers belong
  to that delivery. The absent 08-042 result has no report evidence.
  The scoped reruns cover the changed Ridge APIs and the ticket-tip
  logistic composition. The other children and gallery notebooks retain their
  historical evidence. Use the exact child paths above and their documented
  check commands to refresh that evidence for wider acceptance.
- The supplied open implementation PR list was empty. Tracker #8 is the
  administrative record. The clean, detached `moxie-ticket-08` head
  `442b099c` is an ancestor of the audited worktree. Its final routing code
  and test are in `_logistic.mojo` and
  `algorithms/logistic/tests/composition.mojo`. The family source diff
  between `47157e5f` and that ticket head was empty. There was no unique
  interrupted patch to transfer or reconcile.
