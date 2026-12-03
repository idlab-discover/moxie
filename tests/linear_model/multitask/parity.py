"""UNIMPLEMENTED parity test: `MultiTaskLasso` / `MultiTaskElasticNet` and multi-output `enet_path` vs scikit-learn.

Intent: agreement of Moxie's dense multi-task coordinate-descent estimators (coef_, intercept_ broadcast to n_tasks,
predict, dual_gap_, eps_, score, converged flag == no ConvergenceWarning, n_iter_) with
`sklearn.linear_model.MultiTaskLasso` / `MultiTaskElasticNet`, of the multi-output `enet_path(..., return_n_iter=True)`
(alphas, coefs (tasks, features, alphas), gaps, per-alpha iteration counts), dtype preservation (coef_, predict and
path coefs keep the input dtype), and the rejection contract (native error starting "ValueError" iff sklearn raises).
The old pin's enet_path took an `early_stopping` flag; check whether 1.9.1 has it (else drop the "forced" mode).

Scenarios (numpy default_rng(8281); Float32 and Float64):
- Shapes (n,features,tasks) 31x7x3, 11x16x4 (wide), 6x1x2, 9x5x1; last feature column zeroed when features > 1; every
  other row of W zeroed; y = X W + .2 noise + 3; weights uniform(.1,2) with weights[0] = 0.
- Paths (n_alphas 6, tol 1e-5, random_state 24, max_iter 1000): l1_ratio .6 x modes generated, explicit (alphas
  [.1,.8,.1,.3] + coef_init .1), random (selection random), capped (explicit + random + max_iter 2), gram (supplied
  X.T X and Xy), forced (early_stopping False; counts >= 1), positive (sklearn rejects for multi-output);
  weighted (.6) and weighted-gram (1.0): weights linspace(0,2,n), reference on sqrt(normalised weight)-scaled X, y;
  zero y generated (1.0); l1_ratio 0 explicit and generated (generated with l1_ratio 0 is rejected).
- Estimators (alpha .14, tol 1e-5, random_state 24): MultiTaskLasso, MultiTaskElasticNet l1_ratio .35 and 0.0 x modes
  plain, weighted, scalar (sample_weight 3.0), random, random-limit (random, max_iter 2), no-intercept, warm (fit then
  warm_start refit with alpha .04; warnings from the second fit only), zero-target, zero-design, large-alpha (100),
  ols (alpha 0).
- Rejections (MultiTaskElasticNet alpha .2, l1_ratio .5): 1-D y, mismatched rows, 1-D X, inf X, NaN y, alpha -1,
  tol -1, max_iter 0, l1_ratio 1.1, random_state -1, NaN sample weights, wrong-length sample weights.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- rtol = atol = 3e-5 (Float32), 2e-10 (Float64) for fits and paths; Float32 weighted path gaps add atol
  1e-5 * mean(sum y^2) (reduction order can stop on adjacent sweeps).
- n_iter_ in [0, max_iter]; exact only when sklearn's is 0 or max_iter == 2; path counts exact for capped mode or
  all-zero counts.

Native side: tests/linear_model/multitask/parity_driver.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/multitask/parity.py`.
"""
