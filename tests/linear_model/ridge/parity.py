"""UNIMPLEMENTED parity test: `Ridge`, `RidgeClassifier` and `ridge_regression` across all solvers vs scikit-learn.

Intent: agreement of Moxie's dense ridge estimators with `sklearn.linear_model.Ridge` (coef_, intercept_, predict,
score, n_iter_, resolved solver_), `RidgeClassifier` (classes_ exact, decision_function, predict exact, accuracy
score within 1e-12, n_iter_, solver_) and `ridge_regression(..., return_n_iter=True, return_intercept=...)` (coef,
intercept present only when requested, n_iter) for solvers auto/svd/cholesky/lsqr/sparse_cg/sag/saga/lbfgs. For
"auto" the resolved solver must match (sklearn private `resolve_solver_for_numpy` for the function; check the 1.9.1
name). Iteration contract: n_iter_ absent for direct solvers; otherwise exact, except Float32 lsqr with tol < 1e-6
(skipped) and Float32 sag/saga (may differ by one epoch when below the epoch budget). Ridge fitted with
copy_X=False; every case must produce a native result with no error.

Scenarios (numpy default_rng(20260927); Float64 and Float32 unless noted; regression(n,p,k): y = X B + 1.5 + .2 noise,
6 prediction rows; defaults alpha 1, tol 1e-4, max_iter None, random_state 17):
- Ridge x solver auto/svd/cholesky/lsqr/sparse_cg: tall 30x5; wide 8x15 (alpha .5); multi 25x4x3 with per-target
  alpha [.1,1,10]; shared-alpha multi 25x4x2 (alpha 2); weighted (uniform(0,2)); no intercept (alpha 3); tight
  (tol 1e-10, alpha .3); column (n,1) target.
- Ridge: lsqr max_iter 3 tol 1e-12 (30x8); sparse_cg max_iter 2 tol 1e-12; singular cholesky fallback (12x4,
  col3 = col0+col1, alpha 0; Float64 only: Float32 SVD keeps a rounding-level singular value and gives ~1e6
  coefs); wide alpha 0 lstsq fallback (5x9); wide multi alpha [0,0] svd fallback; positive (auto -> lbfgs) 30x6;
  positive multi lbfgs alpha [.5,2]; positive weighted; tiny [[1],[3]] -> [3,7].
- RidgeClassifier x solver auto/svd/lsqr/sag/saga: binary labels {-1,3} (40x4), multiclass {1,3,5,7} (alpha .5).
  Plus (auto): column (n,1) target with imbalance; single class (all 7); class_weight balanced; dict
  {0:2.0, 3:0.5}; sample weights; multilabel indicator (3 columns) plain and balanced; boolean vector y with
  class_weight {False:.75, True:1.5}; boolean (n,1) column with linspace weights and balanced.
- ridge_regression x auto/svd/lsqr/sparse_cg: plain 20x5, multi alpha [.3,3], weighted; positive.
- sag/saga: Ridge tall, wide, weighted 31x5x3 (weights uniform(.1,1.4), every 9th zero, alpha [.3,1,2]),
  signed-weight no-intercept (one weight -.25, max_iter 3, random_state 0); RidgeClassifier balanced + signed
  weights (max_iter 3, random_state 42); ridge_regression weighted (max_iter 4) and zero epochs (max_iter 0).
- ridge_regression return_intercept=True for auto and sag: 31x5x2 with weights uniform(.1,1.2), alpha [.8,2];
  single target max_iter 3.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- rtol t, atol t*max(1, max|y|) for coef/intercept/pred/decision; Ridge score 10t (rtol and atol).
- direct (svd/cholesky incl. fallbacks): Float64 1e-8, Float32 3e-4 (sklearn factorises in float32, native
  accumulates Float64). lsqr: 1e-7 / 3e-4 (SciPy mixes float32 vectors with a float64 iterate).
- sparse_cg: Float64 1e-7; Float32 2e-2 at tol > 1e-8, 3e-4 at tol 1e-10 (SciPy CG runs in float32).
- lbfgs (positive): Float64 1e-6, Float32 1e-5. sag/saga: Float64 1e-8; Float32 3e-5 for fixed budgets, 1e-4
  for converged fits (native eager dense updates vs Cython lazy scaling / Float32 state).

Native side: tests/linear_model/ridge/parity_driver.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/ridge/parity.py`.
"""
