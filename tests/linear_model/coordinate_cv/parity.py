"""UNIMPLEMENTED parity test: dense `LassoCV` / `ElasticNetCV` / `MultiTask{Lasso,ElasticNet}CV` versus scikit-learn.

Intent: numerical agreement of Moxie's coordinate-descent CV estimators (alphas_ grid, alpha_, l1_ratio_, mse_path_,
coef_, intercept_, dual_gap_, predict, score, refit n_iter_) with the matching `sklearn.linear_model` *CV classes,
plus output dtype (coef_ and predict keep the input dtype) and the rejection contract (native ValueError exactly
where sklearn raises ValueError). The old pin also needed a multitask workspace initialiser; plain 1.9.1 should not.

Scenarios (numpy default_rng(221108); Float32 and Float64; (n,p) 31x5, 11x15 (wide), 13x1; y = X b + .4 noise + 2;
weights uniform(.25,4) with every 4th zeroed; folds 3, eps .02, n_alphas 7, tol 1e-6, max_iter 2000):
- Lasso and ElasticNet x modes: auto (l1_ratio [.3,.65,.9]); explicit (alphas [.125,1,.025,.125] incl. duplicate);
  weighted (sample_weight, shuffled KFold(3, shuffle, random_state=42) splits, n_jobs 2, precompute False);
  positive (positive, no intercept, weighted); gram (precompute True, weighted); column (y as (n,1)); random
  (selection='random', random_state 142, shuffled KFold, n_jobs 2); single (1 alpha); zero (y=0; ElasticNet uses
  l1_ratio [0.0] with alphas [.25,1,.65]); short (max_iter 2); scalar (sample_weight=9.0). Non-auto modes use
  l1_ratio [.65].
- supplied-gram-centered: X ~ N(3,1) 22x4, ElasticNetCV(alphas=5, cv=3, l1_ratio [.5], precompute=X.T@X) with
  fit_intercept (supplied Gram invalidated by centring).
- Multitask replay (default_rng(221109)) of every single-target case except gram/centered: y gets 2 extra targets
  (X B + .5 noise + [3,-4], zeroed for mode zero), no precompute/positive; positive mode becomes "no-intercept".
  For multitask without intercept sklearn's scalar 0.0 intercept_ broadcasts to n_targets.
- Rejections (X = arange(18).reshape(6,3), y = arange(6), ElasticNetCV alphas 3, l1_ratio [.5], cv 3): 2-D y for
  single target (multitask variant: 1-D y), NaN in y, l1_ratio [0.0] with generated alphas, cv=7 > n_samples,
  negative alpha in explicit grid. Native error must start with "ValueError".
- ConvergenceWarning/UserWarning/RuntimeWarning ignored; reference gets independent copies (refit may rescale a
  Fortran design in place).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- t = 3e-4 (Float32) / 2e-8 (Float64), rtol t; s = max(1, max|y|). atol: alphas 1e-16, alpha_ 1e-16, l1_ratio_ 1e-15,
  mse_path_ and dual_gap_ t*s^2, coef/intercept/pred t*s, score t.
- Exception: Float32 11x15 lasso gram mse_path_ rtol 0, atol .11 (reproducible with identical Float32 Gram inputs).
- refit n_iter_: exact in Float64, within 1 in Float32.

Native side: tests/linear_model/coordinate_cv/parity_driver.mojo (path passed as argv[1]; composition.mojo and
contracts.mojo in the same folder are separate tests).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/coordinate_cv/parity.py`.
"""
