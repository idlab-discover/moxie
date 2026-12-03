"""UNIMPLEMENTED parity test: batch `dict_learning` and `DictionaryLearning` versus scikit-learn.

Intent: numerical agreement of `moxie.decomposition.dict_learning` (code, dictionary, reconstruction, error trace,
`n_iter`, per-iteration callback `ii` sequence and `current_cost`) with `sklearn.decomposition.dict_learning(...,
return_n_iter=True, callback=...)`, and of the public `DictionaryLearning` estimator (fit_transform, transform on
held-out rows, inverse_transform, components_, error_, n_iter_, n_features_in_, get_feature_names_out, output
dtypes) with `sklearn.decomposition.DictionaryLearning`; the native estimator is also serialized/restored.

Scenarios:
- Function: dtypes Float32/Float64 x method lars/cd x positive_code (False, True for cd only); RandomState(27),
  x 9x5, wide 3x5, code_init uniform(0,.3), dict_init uniform(0,.5), random_state=12. Case table
  (name, data, n_components, alpha, max_iter, init 0=none/1=code only/2=code+dict, positive_dict, tol,
  method_max_iter): default-rank (None,.35,7,0); svd-initialization (3,.35,0,0); warm-initialization (3,.35,0,2);
  warm-truncation (2,.35,0,2); warm-padding (5,.35,2,2); zero-solver-steps (3,.35,2,2,inner=0); warm-sweep
  (3,.35,1,2,inner=1); ignored-lone-initializer (3,.35,1,1: code_init without dict_init is ignored);
  positive-dictionary (3,.35,4,2,positive_dict); wide-overcomplete (wide,6,.35,4,0); seeded-resampling
  (3,100.,3,2: zero atoms resampled); seeded-resampling-constant (zeros 4x3,3,100.,3,0); converged
  (3,100.,15,2,tol=1e-8). Callback steps compared exactly; error trace only when n_iter > 0.
- warm-padding / wide-overcomplete: sklearn pads with Float64 zeros (promotes factors); compare against a Float64
  reference on the same rounded inputs; for Float32 cd in that situation use method_max_iter=8 (bounded
  trajectory before ill-conditioned sweeps diverge).
- Estimator: x 10x5, held 4x5; Float32/Float64 x fit_algorithm lars/cd x transform_algorithm
  omp/lasso_lars/lasso_cd/lars/threshold x split_sign False/True; alpha=.32, transform_n_nonzero_coefs=2,
  split -> n_components=3, transform_alpha=.18, else None/None; max_iter 7 (0 for threshold+split);
  random_state=12. Checks n_iter_, n_features_in_, feature names, train/components dtype == input dtype,
  held code dtype Float64 when split_sign else input dtype, fresh fit().transform() equals fit_transform path,
  error_ absent when n_iter_ == 0. ConvergenceWarning ignored.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- function: Float32 4e-5, Float64 3e-7; estimator: Float32 6e-5, Float64 3e-7; n_iter / callback steps exact.

Native side: tests/decomposition/dictionary/driver.mojo (function), tests/decomposition/dictionary/estimator.mojo
(estimator + serialization round trip); shared helpers tests/decomposition/support/decomposition_testing.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/decomposition/dictionary/parity.py`.
"""
