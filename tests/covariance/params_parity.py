"""UNIMPLEMENTED parity test: keyword updates, nullable resets, clone and refit vs scikit-learn.

Intent: Moxie `get_params` / `set_params` / `clone` semantics on `MinCovDet`, `EllipticEnvelope`,
`GraphicalLasso`, `GraphicalLassoCV` match scikit-learn: `set_params()` returns self; updates show in
`get_params`; nullable params reset to None; fitted attributes unchanged by set_params; clone copies params
and is unfitted; after restoring and updating params, refit results equal scikit-learn's.

Scenarios:
- data(features) = [[(i*(j+3) % 17)/7 + i % (j+2)]] for 40 rows; fit on 2 features, refit on 3; Float64/Float32.
- robust: `random_state=7`; update support_fraction=.8, random_state=13, then None for both; refit with
  assume_centered=True, support_fraction=None, random_state=7 (EllipticEnvelope also contamination=.2).
- GraphicalLasso: covariance='precomputed' -> None; GraphicalLassoCV: cv=3, n_jobs=1 -> None;
  refit with assume_centered=True, verbose=False. Float32 graphical refits used Float64 inputs (sklearn
  Gram kernel rejected Float32 assume_centered).
- compared attrs: covariance_, location_, support_ (robust), offset_ (EE), alpha_ (CV).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float64 2e-8 rtol/atol; Float32 5e-5; support masks and parameter values exact.

Native side: tests/covariance/test_params.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/covariance/params_parity.py`.
"""
