"""UNIMPLEMENTED parity test: byte-for-byte mixture verbose diagnostics on stdout.

Intent: Moxie `GaussianMixture` / `BayesianGaussianMixture.fit` stdout for every `verbose` /
`verbose_interval` / `max_iter` combination must match sklearn's printed output byte for byte (with
ConvergenceWarning silenced).

Scenarios:
- `X = [[-4], [-1], [0], [2], [6]]`; `n_components=1, init_params="random", random_state=0, n_init=2`
- estimators gaussian, bayesian x verbose 0..3 x max_iter 0, 1, 4 x verbose_interval 1, 2 (48 checks)
- for verbose >= 2 the elapsed time (`time lapse <d.ddddd>s\t`) is masked on both sides
- exact

Native side: tests/mixture/verbose_runner.mojo (argv: name verbose max_iter interval)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/mixture/verbose_parity.py`.
"""
