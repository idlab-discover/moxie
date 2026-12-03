"""UNIMPLEMENTED parity test: dense `LassoLarsIC` versus scikit-learn.

Intent: agreement of Moxie `LassoLarsIC` (coef_, intercept_, predict, alphas_, criterion_, alpha_, noise_variance_,
n_iter_, weighted score, ConvergenceWarning count) with `sklearn.linear_model.LassoLarsIC`, including dtypes
(coef_, predict, alphas_ keep input dtype; criterion_ is Float64), len(alphas_) == len(criterion_) == n_iter_ + 1,
matching argmin(criterion_), and native error iff sklearn raises ValueError. For direct (non-Gram) fits compare
against sklearn with copy_X=True: sklearn's in-place column permutation changes the residuals it later evaluates.

Scenarios (RandomState(948); Float32 and Float64; score weights linspace(.5,1.5,n); max_iter 500 default):
- (rows,features) 23x5, 6x5, 5x8; X ~ N(1,1), y = x0 - 2 x2 + .5 noise; max_iter limit 3 when rows <= features
  (stop before the rank-deficient tail) else 500. Grid: criterion aic/bic x fit_intercept T/F x positive F/T x
  precompute auto/False/True/supplied (centred) Gram x noise_variance None/.5; copy_X = not fit_intercept.
- Per shape: (n,1) y with max_iter 2, variance .5; max_iter 0; noise_variance 0. Float32 wide-or-square shapes also:
  precompute False, variance 3.0, compare only the first 8 alphas_/criterion_ entries and skip n_iter/warnings
  (near-zero tail length depends on backend rounding).
- Orthogonal wide eye(5,8), y [5,-3,2,1,0], no intercept, variance .5, all four precompute modes.
- eye(7,3) with zero y: default; no intercept + positive; 2-column y with variance 1 (rejected); criterion "invalid";
  variance -1; max_iter -1; eps -1; NaN y.
- load_diabetes plus 5 random noise columns, standardised, aic and bic (noise variance estimated by OLS).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- rtol = atol = 2e-4 (Float32), 2e-10 (Float64); n_iter_ and warning count exact.

Native side: tests/linear_model/lars/information_criterion.mojo (contracts + reference exchange, binary as argv[1]).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/lars/information_criterion_parity.py`.
"""
