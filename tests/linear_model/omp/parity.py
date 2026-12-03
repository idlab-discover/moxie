"""UNIMPLEMENTED parity test: dense OMP (`orthogonal_mp[_gram]`, `OrthogonalMatchingPursuit[CV]`) vs sklearn.

Intent: agreement of Moxie's orthogonal matching pursuit with scikit-learn at four layers: `orthogonal_mp_gram`
(coefficients, per-target n_iter, per-target return_path paths, "ended prematurely" RuntimeWarning flag per target),
`orthogonal_mp` on a design matrix (precompute False/True/"auto"), `OrthogonalMatchingPursuit` (coef_, intercept_,
predict, score, weighted score, n_features_in_, n_nonzero_coefs_, n_iter_, premature flag) and
`OrthogonalMatchingPursuitCV` (coef_, intercept_, predict, scores, n_features_in_, n_nonzero_coefs_, n_iter_), plus
input rejection (native error starting "ValueError:" for every invalid case). Compare paths per target: sklearn's
combined path truncates the shared step axis when another target stops early.

Scenarios:
- Gram (default_rng(108); Float32/Float64): X (rows,cols,targets) 24x13x1, 8x15x3, 8x8x2; Gram = X.T X, cov = X.T y
  (1 target and all targets) x (n_nonzero, tol) in (None,None) [only cols >= 10], (3,None), (1, .85*|y0|^2),
  (None, .25*|y0|^2) with norms_squared supplied for tol x return_path F/T. Fixed: tie-after-swap (eye3, [1,-1,2]),
  zero cov, dependent Gram [[1,1,0],[1,1,0],[0,0,1]] cov [2,2,1], different-lengths (eye3, [[2,3],[0,-2],[0,1]]),
  singleton ([[1]], [-5]) with n_nonzero = n_features and path; tol 0 with eye3, cov [0,3,0], norms 9 (exact) / 10
  (unreachable). Rejections: no count/tol default on eye3 (cov ones), count 4 > features, count 0, tol -1, tol
  without norms, negative norms, norms of wrong length, non-square Gram, cov of wrong length.
- Design (default_rng(818)): eye3 with y [1,-1,2] (count 3), 2-target y, zero y, y [0,3,0] with tol 0, [[1,0],[1,1]]
  count 2, 1x1, eye16 with arange(1,17) count 16, ones(3,1) tol 0; random (rows,cols,targets) 30x13x1, 8x15x3, 8x8x2
  with (None,None), count 3, (count 1, tol .7*|y0|^2). Each x precompute False/True/auto x return_path F/T. In the
  Gram branch sklearn drops return_n_iter: take n_iter from orthogonal_mp_gram with n_nonzero = max(cols//10, 1)
  when neither count nor tol is set. Rejections (precompute 0/1): count 4, count 0, tol -1, short y, 1-D X, NaN X,
  inf y.
- Estimator (default_rng(819)): (rows,features) 27x20, 9x13; y = 3 + 3x0 - 2x1 + .75x3; other = 10 - 4x_{-1} +
  x_{-2}; targets: 1-D default, (n,1) count 3, [y, noisy other] count 3, [y, noisy] count features+1 with tol 2,
  zeros count 3, [y, other] count 3 (exact sparse: second target may take 2 or 3 steps, premature iff 2) x
  precompute F/T/auto x fit_intercept F/T; score weights linspace(.25,1.5,n). coef_ dtype is the input dtype if
  fit_intercept or Gram is used, else Float64 (sklearn upcasts). Rejections: count 0, count features+1, tol -1,
  short y, NaN y.
- CV (default_rng(821)): (rows,cols) 31x8, 49x63, 43x2; y = 3x0 - 2x1 + .3 noise (+4 with intercept) x
  fit_intercept F/T x cv None, 3, KFold(4, shuffle, random_state=17), TimeSeriesSplit(4) x max_iter None, 0
  ((n,1) y, copy False), 1, min(cols,4) (n_jobs 2 for 0/1). Rank-varying time-series fixture 25x3 (col0
  arange(-12,13), col1 +/-1 from row 5, y = 4x0 + .1x1, max_iter 3, n_jobs -1): longer fold paths must be truncated.
  Rejections: 4 rows, 1 column, 2-column y, zero y, NaN y, max_iter -1, max_iter 4 > features, cv 1, n_jobs 0.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- rtol = atol = 2e-5 (Float32), 2e-12 (Float64) for coefficients, paths, predictions, intercepts and scores; step
  counts, premature flags, n_features_in_, n_nonzero_coefs_, n_iter_ exact.

Native side: tests/linear_model/omp/parity_driver.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/omp/parity.py`.
"""
