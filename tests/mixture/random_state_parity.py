"""UNIMPLEMENTED parity test: shared default MT19937 stream across public mixture calls.

Intent: with no `random_state`, Moxie `GaussianMixture` / `BayesianGaussianMixture` fit, `fit_predict` and
`sample` must consume the global NumPy MT19937 stream (`np.random.seed`) exactly like sklearn, while a seeded
estimator (`random_state=7`) must not advance it. Checks sampled points, component labels, and the next
global uint32 draw afterwards.

Scenarios:
- `np.random.seed(31)`; `X = arange(12.0).reshape(6, 2)`; params `n_components=2, covariance_type="diag",
  init_params="random_from_data", max_iter=0`
- GaussianMixture fit, `sample(3)`; `sample(0)` raises ValueError
- BayesianGaussianMixture `fit_predict`, `sample(5)`
- seeded GaussianMixture(random_state=7) fit, `sample(4)`
- tail: `np.random.randint(0, 2**32, dtype=np.uint32)` must equal the runner's next global uint32

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- points rtol=1e-9, atol=1e-11; labels and tail draw exact

Native side: tests/mixture/random_state_runner.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/mixture/random_state_parity.py`.
"""
