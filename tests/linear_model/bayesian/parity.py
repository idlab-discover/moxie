"""UNIMPLEMENTED parity test: `BayesianRidge` fit/predict versus scikit-learn.

Intent: numerical agreement of Moxie `BayesianRidge` (coef_, intercept_, sigma_, scores_, alpha_, lambda_, X_offset_,
X_scale_, n_iter_ exact, predict mean and return_std) with `sklearn.linear_model.BayesianRidge`, plus the rejection
contract (when sklearn raises ValueError/FloatingPointError the native fit must report an error) and an independent
posterior identity check: ||(lambda I + alpha Xc^T W Xc) sigma - I||_inf < c * cond(precision), c = 2e-6 (Float32)
/ 2e-12 (Float64), with Xc centred by the native offset and sqrt(sample_weight)-scaled; covers wide-X null spaces.

Scenarios (each in Float64 and Float32; numpy default_rng(20261016); defaults fit_intercept, compute_score=True,
max_iter=300, tol=1e-3, alpha_init/lambda_init None, all hyperpriors 1e-6; 6 prediction rows):
- shapes (n,p) 30x5, 5x12 (wide), 7x7, 12x1, 1x3 with y = X b + .2 noise + 3, x fit_intercept True/False, each
  plain, weighted (uniform(.5,2)), and one-step (max_iter 1, alpha_init .5, lambda_init .3, alpha_1 .1, alpha_2 .2,
  lambda_1 .1, lambda_2 .2).
- 20x4 fixtures: column-target y (n,1); zero-weights (arange%3); constant-y; zero-y; constant-X; zero-X; shifted
  (X+100); zero-alpha-init and zero-lambda-init (compute_score False); zero-hyperpriors; rank-deficient
  (col3 = col0 + col1); ill-conditioned (+1e-7 noise); custom-init (alpha_init .1, lambda_init 1e-3).
- evidence-log: X zeros 4x1, y [.5,-.5,1,-1], no intercept, max_iter 1, alpha_init .3, lambda_init .7 (zero
  singular values isolate the log terms of the evidence from SVD differences).
- All warnings ignored on the reference side.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- rtol = atol = 1e-7 (Float64: Jacobi vs LAPACK rounding), 3e-4 (Float32: reference accumulates in Float32, native
  in Float64). Float32 alpha_/lambda_ rtol 3e-3 (strong shrinkage; wide Float32 fixture differs 0.19% from LAPACK).
- evidence-log Float64 scores: rtol 0, atol 2e-14. n_iter_ exact.

Native side: tests/linear_model/bayesian/parity_driver.mojo (reads case lines, emits per-case results).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/bayesian/parity.py`.
"""
