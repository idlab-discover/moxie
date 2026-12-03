"""UNIMPLEMENTED parity test: dense `IterativeImputer` with `BayesianRidge` vs scikit-learn (core case table).

Intent: Moxie `IterativeImputer` (default `BayesianRidge` estimator) must match `sklearn.impute.IterativeImputer`
on fit_transform and transform values, posterior draws, RNG stream position after fit/transform (MT19937 state
position + next uint32), `n_iter_`, `n_features_in_`, `n_features_with_missing_`, `get_feature_names_out()`,
`imputation_sequence_` (feat_idx and neighbor_feat_idx order), initial imputer `statistics_`, and the verbose
replay log events ("Completing matrix with shape", "Ending imputation round i/n"). This file was also the shared
oracle helper (`oracle()` returning pinned IterativeImputer/BayesianRidge, `load`, `REVISION`, `SOURCE`,
`FAMILY`) for the other tests/impute/iterative/*_parity.py files.

Scenarios (defaults random_state=17, max_iter=4, add_indicator=True; each in Float64 and Float32):
- X: default_rng(415) normal 16x5 with col3 = 2*col0 - col1 + 0.3*col3, col4 constant 5, NaNs in cols 0-3;
  Z 4x5 with NaNs in cols 0, 2, 4 (col 4 has no training NaN -> new missing mask).
- imputation_order ascending/descending/roman/arabic/random x skip_complete False/True; n_nearest_features 1, 3,
  8 (random order); repeat-random (second fit_transform continues the stream); default-stream (random_state=None,
  global seed 17); scaled-tol (max_iter=20, tol=0.02); zero-tol (max_iter=4, tol=0).
- tolerance-boundary cases (estimator fit_intercept=False, skip_complete, max_iter=2): tol-dtype-boundary
  ([[0,2],[0,2],[0,nan]], tol=1.0000000000000002), row-sum-dtype-boundary (diag [8, 3x 2**-21] + NaN row,
  tol=(2+2**-22)/8), pairwise-row-sum-23/52 (diag [16] + 7x 8*2**-bits; NumPy pairwise row sum vs sequential
  sum decides convergence).
- scalar-bounds (min -0.1, max 0.2); all-missing-transform; one-feature; all-missing-fit (+ keep_empty_features,
  + add_indicator=False); new-mask-False/True (complete training); zero-scale (all zeros).
- empty-{keep}-{strategy}: missing_values=-10.0, an all-missing column, initial_strategy mean/median/
  most_frequent/constant (fill_value=0.75), per-feature bounds [-1..-5]/[1..5].
- initial-only (max_iter=0, median); verbose-replay (verbose=2, tol 0, max_iter 2), verbose-summary (verbose=1),
  verbose-all-missing-query, verbose-initial-only, verbose-empty-sequence.
- configured-bayesian (BayesianRidge(max_iter=1, fit_intercept=False)).
- sample_posterior=True, tol=1e6: posterior-unbounded, posterior-bounded (per-feature bounds), posterior-global
  (random_state=None, random order, 3 nearest), posterior-repeat-fit (transform then refit), snapshot-False/True
  (random_state is a RandomState(17) after 3 random_sample + 1 standard_normal draws), posterior-skip-complete
  (max_value=0), posterior-no-draws (min_value=30), posterior-all-missing-query, posterior-initial-only; for
  posterior cases transform(Z) twice (second draw differs) and compare RNG states after each.
- discrete inputs (Float64 output, missing_values=-1 unless noted): integer-contiguous (int64 X, int32 Z),
  integer-reversed (int16 reversed views), integer-strided (int32 strided view, float64 Z), integer-query,
  integer-nan-marker (uint8, default NaN marker), integer-rounded-marker (uint64 around 2**53, marker 2**53 shared
  by two integers after Float64 rounding), boolean-default-marker, boolean-false-marker (missing_values=0),
  boolean-true-marker (missing_values=1, sample_posterior, max_iter=2).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- values and statistics: Float64 atol=rtol=5e-8, Float32 3e-4; RNG states, counts, names, sequences and verbose
  events exact.

Native side: (missing) - the previous file generated a Mojo driver per case at runtime (builds/iterative/
parity_driver.mojo) from the case table; no checked-in driver exists.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/impute/iterative/parity.py`.
"""
