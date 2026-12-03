"""UNIMPLEMENTED parity test: dense `LarsCV` and `LassoLarsCV` versus scikit-learn.

Intent: agreement of Moxie `LarsCV` / `LassoLarsCV` (coef_, intercept_, predict, alphas_, cv_alphas_, mse_path_,
coef_path_, active_, alpha_, n_iter_, weighted score, number of UserWarnings) with
`sklearn.linear_model.LarsCV` / `LassoLarsCV`; dtypes (predict, coef_, cv_alphas_ keep input dtype; mse_path_ is
Float64); the selected alpha index argmin(mean mse_path_) must match; native error iff sklearn raises ValueError.

Scenarios (RandomState(1845); Float32 and Float64; score weights linspace(.5,1.5,n); defaults cv None (5-fold),
max_iter 500, max_n_alphas 1000, eps float64 eps, n_jobs 1):
- X 29x5 ~ N(2,1), y = x0 - 1.25 x2 + .8 noise. For Lars and LassoLars: fit_intercept F/T x precompute auto/False/
  True/supplied centred Gram x max_iter 2/500 (copy_X = fit_intercept); (n,1) y with KFold(4, shuffle,
  random_state=23), n_jobs 2, max_n_alphas 6; TimeSeriesSplit(3), n_jobs -1, max_iter 2; cv 4, max_iter 0,
  max_n_alphas 2; eps 0; max_n_alphas 0; max_iter -1; n_jobs 0; cv 30 (> n); 2-column y; zero y; NaN y.
- load_diabetes with features divided by their std (near-dependent columns), n_jobs 2.
- LassoLarsCV positive (n_jobs 2, max_n_alphas 7) and positive with precompute False, cv 4.
- Wide 9x13 (y = x1 - 2 x0 + noise), cv 3, max_iter 3, both estimators; single feature 7x1, y = x+1, LassoLarsCV
  cv 7 (leave-one-out sized folds).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- rtol = atol = 2e-4 (Float32), 2e-10 (Float64); n_iter_, active_, warning count exact.
- Diabetes Float32 (path rounding amplified by lowest-alpha folds): LassoLarsCV coef_path_ 4e-4, LarsCV mse_path_ 3e-3.

Native side: tests/linear_model/lars/cross_validation.mojo (contracts + differential driver, binary passed as argv[1]).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/lars/cross_validation_parity.py`.
"""
