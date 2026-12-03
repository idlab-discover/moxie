"""UNIMPLEMENTED observation script: covariance readiness audit of public methods, refit state and edge cases.

Intent: not a pass/fail parity test. Fits every covariance estimator natively and with scikit-learn
(`EmpiricalCovariance`, `ShrunkCovariance`, `LedoitWolf`, `OAS`, `MinCovDet`, `EllipticEnvelope`,
`GraphicalLasso`, `GraphicalLassoCV`) plus the module helpers, and records all observed differences
(values, raised error types, warnings, stdout) as JSON under builds/audit; `--strict` exits nonzero on any
difference. Threads pinned to 1 (OMP/OPENBLAS). Seeds 872, 310, 1510, 44, 7.
Also absorbs two deleted siblings:
- `gaps_parity.py` (strict gate): ran `shrinkage_boundaries`, `graphical_extensions`, then the refit and
  diagnostics sections below and FAILED on any difference in: diagnostics; `*-invalid` / `*-parameter`
  refit cases; `*-float64-numerical` cases; LedoitWolf/OAS `*-numerical` cases (both dtypes). Float32
  numerical cases of the other estimators were tolerated (reference CD Float32 buffer errors).
- `numerical_focus.py` (observation): isolated inverse/cost and singular-CV differences (see last bullets).

Scenarios:
- refits: X = normal(40,2)+[1,-2] (seed 872), Float64/Float32, every estimator (MinCovDet/EllipticEnvelope
  `random_state=7`; GraphicalLassoCV `alphas=[.3,.1], cv=3`). Snapshot all fitted attrs (`covariance_`,
  `location_`, `precision_`, `shrinkage_`, raw_*/support_/dist_, `offset_`, `alpha_`, `n_iter_`, `costs_`,
  `cv_results_` alphas/mean/std/splits), `get_precision`, `mahalanobis`, `error_norm`, `score` (EE: predict,
  decision_function, score_samples, score(X, predict(X)))). `set_params(assume_centered=True)` must not change
  fitted state; `clone` must be unfitted. Then refit on: `invalid` (NaN (40,3)), `numerical` (zeros for
  robust/graphical; 1e200 / 1e30 for the rest), `success` (1.2X+.5), `parameter` (invalid params:
  shrinkage=-1, block_size=0, support_fraction=2, contamination=.7, tol=-1). Failed refit must raise the same
  error type and leave prior fitted state intact and usable.
- graphical edges: normal(30,3) seed 310, col1 += .8 col0; cd/lars; scenarios zero_iterations, one_iteration,
  ill_conditioned (col1 = col0 + 1e-7 col1), constant column; alpha .01; `GraphicalLasso` both
  `assume_centered`, and `graphical_lasso(emp, alpha in {.01, 0})` with costs/n_iter; error outcomes compared.
- CV edges: normal(53,4) seed 1510, col1 += .6 col0, + linspace(-.7,1.3,4); cd/lars; max_iter 0/1/20/100
  ("singular_baseline" = first 6 rows); `GraphicalLassoCV(alphas=3, n_refinements=2, cv=3)` both
  `assume_centered`; compare alpha_, cv_results_, covariance/precision/location/costs/n_iter/score/mahalanobis,
  and selected-alpha index independently of nearby alpha values.
- helpers on tiny inputs (regular, asymmetric precision, NaN, singleton row, constant rows): `empirical_covariance`
  (+centered), `shrunk_covariance`, `log_likelihood`, `ledoit_wolf`, `ledoit_wolf_shrinkage`, `oas`,
  `fast_mcd(random_state=7)`; errors must match by type.
- diagnostics: per estimator, a singleton / duplicated-column / normal input (verbose, max_iter=1 for graphical);
  every sklearn warning category + message stem must appear in native stderr; stdout presence must match.
- numerical_focus: ill-conditioned graphical lars costs vs costs of a Float64-widened reference (labelled
  diagnostic only); native inverse of the ill-conditioned empirical covariance vs `scipy.linalg.inv` with
  `assume_a` in {None, sym, gen, pos} and dtype/Float64 workspaces (residual ||AP-I|| scaled);
  KFold(3) folds of the 6-row CV baseline: native vs `EmpiricalCovariance` score, precision, logdet
  cross-evaluated (native/NumPy logdet of each side's precision, exact rational determinant sign).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- 2e-8 rtol/atol Float64, 5e-5 Float32; `n_iter` and selected index exact; state preservation exact.
- No widened or tie-normalized reference; widened inverse/cost results are diagnostics, never parity.

Native side: tests/covariance/audit_driver.mojo (estimator kinds 0-7, helpers kind 8);
`builds/audit_graphical_driver` and `builds/audit_cv_driver` (missing as named; same input format as
tests/covariance/graphical/parity_driver.mojo and tests/covariance/graphical/cv_parity_driver.mojo);
`builds/singular_driver` = tests/covariance/singular_driver.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/covariance/audit.py`; also `gaps_parity.py` and
`numerical_focus.py` at the same revision.
"""
