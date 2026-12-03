"""UNIMPLEMENTED parity test: dense NuSVC calibration, ordinary and frozen.

Intent: Moxie calibration of a dense `NuSVC` base vs sklearn `CalibratedClassifierCV(NuSVC(...))`, using
`decision_function` as the calibration response. Checks exact `classes_`, predictions and accuracy on a
held-out set, and `predict_proba` agreement.

Scenarios:
- fixture(start, size, classes, wide): `codes = rows % classes`,
  `X = column_stack((8*codes + rows%11, 3*codes + rows**2 % 17))/4`, `y = 7*codes - 3` or `2**53 + codes`
- ordinary: `NuSVC(nu=0.3, tol=1e-9)`, cv=3, 3 classes, fit fixture(0, 48, 3), query fixture(48, 18, 3)
- frozen: binary wide labels, prefit `NuSVC(nu=0.3, tol=1e-9, decision_function_shape="ovo")` on
  fixture(0, 48, 2, wide), `FrozenEstimator`, cv=3 on fixture(48, 24, 2, wide), query fixture(72, 18, 2, wide)

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions, accuracy exact; probabilities atol=5e-6, rtol=0

Native side: tests/calibration/test_nu_svc_adapter.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/calibration/check_nu_svc_adapter.py`.
"""
