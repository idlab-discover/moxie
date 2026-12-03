"""UNIMPLEMENTED parity test: private LAR endpoint vs scikit-learn `lars_path_gram`.

Intent: the private Gram-based LAR solver used by graphical lasso mode='lars' must match
`sklearn.linear_model.lars_path_gram(Xy, Gram, n_samples, alpha_min=penalty/n, eps, method='lar',
return_path=False)` final coefficients, and must leave Gram and Xy inputs bitwise unchanged.
No public LassoLars API is claimed.

Scenarios:
- random: seeds 0..23, X = normal(20,9) with col1 += 2 col0, y = normal(20); Gram = X.T X, Xy = X.T y;
  penalty = fraction * max|Xy| for fraction in {0, .01, .2, .8, 1, 1.2}; eps = machine eps
  (interior knots, full paths, sign crossings).
- constructed (fraction in {0, .1, .9, 1.1} x eps in {machine eps, 1e-5}): one (1x1), zero Xy, tied
  (I, [2,-2,2,-2]), duplicate (all-ones Gram), rejected pivot (diag[1, 1e-16, 2]), nearly_duplicate
  ([[1,1-1e-12],[1-1e-12,1]]).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float64 rtol = atol = 2e-9 (triangular reduction and correlation rounding); inputs unchanged exactly.

Native side: tests/covariance/graphical/lars_parity_driver.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/covariance/graphical/lars_parity.py`.
"""
