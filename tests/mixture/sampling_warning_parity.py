"""UNIMPLEMENTED parity test: mixture sampling at singular / indefinite full and tied covariances.

Intent: Moxie `GaussianMixture` / `BayesianGaussianMixture.sample(6)` after overwriting the fitted covariance
vs sklearn: warning contract (RuntimeWarning "covariance is not symmetric positive-semidefinite." only for the
indefinite case, none for singular; native side reports it on stderr as `RuntimeWarning: <msg>`), output
shapes (points 2-D 6x2, labels 1-D size 6), labels and draws.

Scenarios:
- `X = [[1, 0], [-1, 0], [0, 2], [0, -2]]`, `random_state=0`
- estimators gaussian, bayesian x covariance_type full, tied
- covariance set to `diag([1, v])` with v = 0.0 (singular) and v = -5e-8 (indefinite) -> 8 checks

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- labels exact; |points| rtol=1e-14, atol=1e-16 (SVD factors of a diagonal covariance can differ by column
  signs, so magnitudes are compared)

Native side: tests/mixture/sampling_warning_runner.mojo (argv: name kind case)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/mixture/sampling_warning_parity.py`.
"""
