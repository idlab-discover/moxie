"""UNIMPLEMENTED parity test: `Lars` and `LassoLars` estimators versus scikit-learn.

Intent: agreement of Moxie `Lars` / `LassoLars` (coef_, intercept_ broadcast per target, predict, weighted score,
per-target n_iter_, alphas_, coef_path_ and active_ when fit_path) with `sklearn.linear_model.Lars` /
`LassoLars`, ConvergenceWarning count, dtype preservation (coef_ and predict keep the input dtype), and the
rejection contract (native error iff sklearn raises ValueError/IndexError). Native inputs are read-only: for direct
(non-Gram) multi-output fits compare against sklearn with copy_X=True because sklearn's in-place column swaps leak
into the next target's fit.

Scenarios (RandomState(112); Float32 and Float64; score weights linspace(.5,1.5,n); defaults n_nonzero_coefs /
max_iter limit 3, alpha .08, eps float64 eps, random_state 102):
- (rows,features) 24x5 and 6x9 (wide), X ~ N(2,1), y ~ N(5,1) with 2 targets; Lars, LassoLars, LassoLars positive x
  fit_path T/F x fit_intercept T/F x precompute auto/False/True/supplied Gram (centred when fit_intercept, with
  supplied Xy) x target 1-D, (n,1), (n,2); copy_X = not fit_intercept.
- Per estimator variant: jitter .25 with limit 2 (1-D), jitter .25 (2 targets; no score), eps 0, limit -1.
- Edge/rejection probes: LassoLars max_iter 0, alpha -1, eps -1; Lars with a wrongly shaped supplied Gram
  eye(features+1); Lars jitter -1.
- 9x3 random X with (9,1) target, Lars jitter .25 limit 2; LassoLars with all-NaN y (rejected).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- rtol = atol = 2e-4 (Float32), 2e-10 (Float64) for coef/intercept/pred/score/alphas/path; outputs, warnings,
  active_ and n_iter_ exact; output key sets must match.

Native side: tests/linear_model/lars/estimators.mojo (contracts + parity driver, binary passed as argv[1]).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/lars/estimator_parity.py`.
"""
