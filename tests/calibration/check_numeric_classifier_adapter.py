"""UNIMPLEMENTED parity test: calibration of generic dense classifiers (Ridge, GPC, MLP) incl. frozen bases.

Intent: Moxie calibration adapters for dense numeric classifiers vs sklearn `CalibratedClassifierCV` around
`RidgeClassifier`, `GaussianProcessClassifier` and `MLPClassifier`, including `FrozenEstimator` prefit
bases. Checks exact `classes_`, predictions and accuracy on a held-out query set, and `predict_proba`
agreement.

Scenarios:
- fixture(start, size): `codes = rows % 2`, `X = column_stack((8*codes + rows%11, 3*codes + rows**2 % 17))/4`,
  `y = 7*codes - 3`; train fixture(0, 36), query fixture(36, 14), prefit fixture(50, 28),
  `weights = 1 + arange(36) % 5`
- ridge: `RidgeClassifier(solver="cholesky")`, cv=3, ensemble=False, Float32 X, Int32 y, weighted
- gpc: `GaussianProcessClassifier(optimizer=None)`, cv=3, Float64
- MLP base: `hidden_layer_sizes=(3,), activation="tanh", solver="adam", batch_size=8, learning_rate_init=0.02,
  max_iter=40, tol=0, random_state=42` (ConvergenceWarning ignored), Float32 X
- mlp: cv=3, ensemble=False, weighted; frozen_mlp: `FrozenEstimator(prefit)`, cv=3; bool_mlp: bool labels
  `y > 0`, weighted; wide_frozen_mlp: labels `2**53 + (y > 0)` with frozen prefit base

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions, accuracy exact
- probabilities: ridge, gpc atol=5e-6; MLP cases atol=2e-4 (sklearn's sigmoid objective uses the MLP
  response's Float32 dtype); rtol=0

Native side: tests/calibration/test_numeric_classifier_adapter.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/calibration/check_numeric_classifier_adapter.py`.
"""
