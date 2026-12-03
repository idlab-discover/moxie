"""UNIMPLEMENTED parity test: native MinCovDet / EllipticEnvelope / fast_mcd vs scikit-learn.

Intent: numerical and combinatorial agreement of Moxie robust covariance with scikit-learn given the same
integer seed (native draws from a legacy RandomState port, so subsets match): fast_mcd outputs,
MinCovDet raw/reweighted estimates, correct_covariance / reweight_covariance post-processing,
EllipticEnvelope fit_predict / predict / decision_function / score_samples / score / error_norm, and
accuracy-score sample_weight validation errors.
Tie breaking: sklearn uses NumPy's unstable argsort/argpartition; the old test replaced the `np` used by
`_robust_covariance` with a proxy whose argsort is stable and argpartition keeps lowest indices among ties
(the documented native rule). Reimplementation must reproduce that (monkeypatch) or avoid exact ties.

Scenarios:
- kinds (n, p, support_fraction, assume_centered, contamination), data = N @ U(.5,2) with ~10% shifted
  outliers, seed 9000 + 10*kind_index + seed (3 seeds; 1 for n > 700): small (40,2,None,F,.1),
  moderate (120,5,None,F,.2), fraction (80,3,.7,F,.1), full_support (30,2,1.0,F,.05),
  centered (60,3,None,T,.1), univariate (35,1), univariate_full (20,1,1.0,F,.3), subsets (700,3),
  merged_full (1600,2); Float64/Float32; X_test 15 rows, y = -1 for first 2 else 1.
- `fast_mcd` default and with custom `cov_computation_method` (empirical + .125 I).
- MinCovDet store_precision 0/1: raw_*, location_, covariance_, support_, dist_, precision, score, mahalanobis;
  post-process steps 0..2 alternating correct_covariance / reweight_covariance (returned + stored attrs).
- EllipticEnvelope: offset_, predict, decision, score_samples, score(X_test, y), covariance_.
- error_norm on comparison matrix and a negatively strided view, all norm/scaling/squared combos; invalid norm
  and (0,0) shape errors; NaN/+Inf/-Inf entry (exact equality).
- score with sample_weight: positive, signed, wrong lengths (n-1, n+1), (n,1) column, empty, NaN/Inf/-Inf,
  all-zero, cancelling (1,-1); weighted strided label column. Errors matched by type prefix.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- supports, predictions, fit_predict, EE score, weighted scores: exact.
- estimates/distances/scores: 50 p eps kappa |x| + 4 n eps |x| (kappa = max cond of raw/reweighted
  covariance), plus Float32 location term 2 sqrt(|x| lam) dm sqrt(p) + lam dm^2 p, dm = n eps max|X|,
  lam = 1/lambda_min(raw covariance), on non-location/covariance outputs.

Native side: tests/covariance/robust/parity_driver.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/covariance/robust/parity.py`.
"""
