"""UNIMPLEMENTED parity test: online dictionary learning versus scikit-learn.

Intent: numerical agreement of `moxie.decomposition.dict_learning_online` and `MiniBatchDictionaryLearning`
(components, train/held-out codes, inverse_transform, n_steps_, n_iter_, n_features_in_, feature names, and the
callback's step index `i` and `batch_cost` sequence) with `sklearn.decomposition.dict_learning_online` and
`sklearn.decomposition.MiniBatchDictionaryLearning`, covering fit, partial_fit resumption, early stopping and
atom resampling. The native estimator is round-tripped through serialization before comparison.

Scenarios:
- RandomState(27): x 8x5, held 4x5, dict_init 3x5; defaults count=3, alpha=.36, fit lars, transform omp,
  max_iter(epochs)=4, batch_size=3, shuffle=False, tol=0, max_no_improvement=None, transform_alpha=.23,
  transform_max_iter=1000, random_state=12. Modes: fit (fit_transform+transform), partial
  (partial_fit train, held, train), fit_partial (fit then partial_fit held), function (return_code=True),
  dictionary_only (return_code=False; native must not emit a train code).
- Cases: default-code; shuffle-with-randomized-init (no dict_init); overcomplete-wide (x[:3], count=7, batch=2,
  shuffle, epochs=2); zero-data (zeros 4x5, batch=2, epochs=2); inferred-count (count=None); truncate-init (count=2);
  pad-init (count=5, alpha=50); zero-epochs; zero-solver-steps (function, cd, method_max_iter=0);
  zero-solver-steps-transform (cd, lasso_cd, 0); batch-exceeds-row-count (batch=100); tol (epochs=10, tol=10);
  no-improvement (alpha=50, epochs=9, patience=2); zero-patience (epochs=8, patience=0); split-code (split_sign,
  lasso_lars); threshold; lars-transform; partial (batch=2, shuffle); partial-with-atom-resampling (count=5,
  alpha=50, threshold); fit-then-partial (shuffle, epochs=2); zero-epochs-then-partial; function; dictionary-only;
  positive-cd (cd, lasso_cd, batch=4, positive_code+positive_dict, shuffle, epochs=3); cd-remainder (cd, lasso_cd,
  batch=7, epochs=2; Float32 uses solver_iter=8 with a Float64 oracle because old sklearn CD passed a Float64
  coefficient view for zero-padded one-sample systems).
- Singletons (no init): single-sample-function, single-sample-fit, single-sample-split-transform (held[:1]),
  single-sample-partial, single-sample-resumed-update (fit_partial with held[:1]), single-feature (x[:, :1], count=1).
- All in Float32 and Float64; ConvergenceWarning ignored.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32 1.5e-4, Float64 2e-7 (arrays and callback costs); integer counters (n_*) and callback steps exact.

Native side: tests/decomposition/online_dictionary/driver.mojo (plus serialization.mojo in the same folder);
helpers tests/decomposition/support/decomposition_testing.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/decomposition/online_dictionary/parity.py`.
"""
