"""UNIMPLEMENTED parity test: dense `Lasso` / `ElasticNet` fits and `lasso_path` / `enet_path` versus scikit-learn.

Intent: numerical agreement of Moxie's coordinate-descent estimators (coef_, intercept_, predict, dual_gap_, score,
n_iter_) and path functions (alphas, coefs, dual gaps, per-alpha n_iter with return_n_iter=True) with
`sklearn.linear_model.Lasso` (l1_ratio == 1) / `ElasticNet` and `lasso_path` / `enet_path`, including the
ConvergenceWarning contract (native `unconverged` count == number of ConvergenceWarnings sklearn emits; for warm
fits only the second fit counts), random coordinate selection order, warm starts, and computed/supplied Gram.

Scenarios (numpy default_rng(20260930); Float64 and Float32):
- Estimator fixtures (name,n,p,outputs): tall 30x5, wide 8x15, multi 30x4 with 3 targets, tiny 2x1, constant
  (X=1) 8x3; y = X B + .1 noise + 2; 4 prediction rows; l1_ratio 0, .5, 1 x modes plain, weighted
  (uniform(.2,2), first weight 0 when n>2), positive, no-intercept, warm (fit, then refit with alpha*.5 and
  warm_start), one-iteration (max_iter 1), zero-target, large-alpha (100), column ((n,1) y; single-output only);
  alpha .1, tol 1e-4, max_iter 1000.
- Random selection: tall/multi cases in modes one-iteration/warm/weighted/positive replayed with
  selection='random', random_state 0 and 4294967295 (short sweeps expose the sampled order).
- Gram: computed (precompute=True) for weighted/positive/no-intercept/warm/one-iteration/zero-target; supplied Gram
  (of sqrt(normalised weight)-scaled X) for non-constant no-intercept/weighted/warm/one-iteration, where weighted,
  warm and one-iteration use symmetric +/-X row pairs (y negated) so the weighted mean stays inside sklearn's 1e-8
  centred-Gram check; replaced-gram: warm tall/wide (non-random) with X+2 and Gram of shifted X (invalidated by
  centring -> sklearn recomputes).
- Path fixtures: tall 31x5, wide 9x13 (last column zero), singleton 5x1; y = X b + .1 noise + 1; (l1_ratio, mode):
  (.5,default) (1,default) (.3,explicit) (1,explicit) (0,explicit) (1,one) (.5,positive) (1,positive)
  (1,negative-correlations: |X|, -|y|, positive, 7 alphas) (.5,zero-target, 7) (1,one-iteration) (.3,increasing:
  7 alphas, eps 3). Defaults n_alphas 100, eps 1e-3, max_iter 1000; explicit/one-iteration use alphas
  [.15,4,.4,.15] and coef_init (last entry 0); positive mode 11 alphas. Random seeds 0/4294967295 for
  one-iteration/positive/explicit. Each replayed with precompute=True, supplied Gram (+ Xy when the grid is
  generated), and precompute='auto' for default.
- Weighted paths (default/positive/one-iteration, all Gram variants): weights linspace(0,4,n); the reference is
  the unweighted path on sqrt(normalised weight)-scaled X, y (and Gram/Xy), tol 1e-6 (1e-4 for max_iter 1),
  eps .03 for generated grids; skip Float32 Lasso generated-grid wide-Gram cases (diverge from sklearn even with
  pre-scaled inputs).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Estimators: rtol t, atol t*s^2 with t = 1e-8 (Float64) / 3e-4 (Float32, BLAS reduction order), s = max(1, max|y|).
- Paths: alphas rtol 2e-9 / 2e-6, atol 1e-17; coefs rtol t atol t*s; dual gaps rtol t atol t*s^2.
- n_iter exact in Float64 (estimators and paths); Float32 counts only recorded (threshold-sensitive). Path counts
  must lie in [0, max_iter].

Native side: tests/linear_model/elastic_net/parity_driver.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/elastic_net/parity.py`.
"""
