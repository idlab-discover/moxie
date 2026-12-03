"""UNIMPLEMENTED parity test: native LedoitWolf / OAS / ledoit_wolf* / oas vs scikit-learn.

Intent: numerical agreement of Moxie `LedoitWolf`, `OAS`, `ledoit_wolf`, `ledoit_wolf_shrinkage`, `oas` with
scikit-learn for both `assume_centered` and `store_precision`: shrinkage coefficient, location_, covariance_,
get_precision(), score(X_test), mahalanobis(X_test). Public Float32 paths preserve the input dtype as sklearn
does. Overflow/cancellation gates live in shrinkage_boundaries.py.

Scenarios:
- kinds (n,p), data = N @ diag(U(.5,3)), seed 5000 + 100*kind_index + seed (3 seeds): tall (60,4),
  square (12,10), wide (5,8), many_features (30,60), single_feature (20,1), two_samples (2,3),
  single_sample (1,3), constant_column (25,3), offset (+1e3, 40x3); Float64/Float32; X_test 6 rows
  (4 random rows for tiny n).
- `ledoit_wolf_shrinkage(block_size in {1000, 1, 3})`, `ledoit_wolf(block_size=2)`, `oas`.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1; eps = dtype unit roundoff):
- shrinkage: 200 p eps c + 4 r, c = (|beta_/n| + |delta_|)/(n p |delta|) + 1 (formula cancellation factor),
  r = |sklearn - exact Float64 evaluation of the same formula| (reference's own rounding; 0 for Float64).
- location: 4 n eps max(1, max|X|); covariance: 4 n eps scale(S) + shrink_tol * max|S - mu I|.
- precision: (50 p eps kappa + |P| cov_tol) |P|; mahalanobis adds location term (dm = n eps max|X|);
  score: p * relative * max(1,|score|) + location term. Rank-deficient scores only checked for definedness.

Native side: tests/covariance/shrinkage/parity_driver.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/covariance/shrinkage/parity.py`.
"""
