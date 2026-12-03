"""UNIMPLEMENTED parity test: dense sparse coding (`sparse_encode`, `SparseCoder`) versus scikit-learn.

Intent: numerical agreement of Moxie's functional `sparse_encode` and `SparseCoder` (transform, fit_transform,
restored-after-serialization fit_transform, inverse_transform) with `sklearn.decomposition.sparse_encode` /
`SparseCoder` for all transform algorithms, including consumption of user-supplied `gram`/`cov`, warm `init`,
`positive`, `split_sign` (sklearn returns Float64 codes when split_sign, else input dtype) and degenerate inputs.

Scenarios (Float32 and Float64, RandomState(12)):
- threshold: (n,p,k) in (9,5,3),(4,3,7),(1,1,1) x alpha None/0/.2/5 x positive x split_sign x use_cov, with a
  perturbed cov = d@x.T + .125 to prove the supplied covariance is consumed.
- lasso_cd: fixtures tall 9x6/k3, wide 4x3/k7, single-sample 1x5/k3, singleton, zero (x=0, first atom 0),
  orthogonal (d=eye) x positive x modes defaults(alpha None), gram (supplied gram + split_sign), warm-one-step
  (init uniform(0,.3), max_iter=1, gram scaled by 1.25 to prove it drives updates), large-alpha (10),
  rank-deficient (last atom zeroed), unpenalized (alpha 0, orthogonal only), cold-zero-steps (max_iter 0),
  warm-zero-steps (init -.25, gram, max_iter 0); other alpha .35. cov is passed as a constant 50 matrix and
  must be ignored (sklearn's Lasso computes its own correlations). Ignore ConvergenceWarning and alpha=0 warnings.
- omp: fixtures tall 9x24/k5, overcomplete 4x3/k7, single-sample, singleton, zero-correlation, dependent atoms,
  tie-after-swap ([[1,1,2]], eye3), small-correlation (1e-9) x n_nonzero_coefs None/min(k,2)/k x
  (use_gram, use_cov) all four combos (gram scaled 1.25, cov from x+.125); split_sign when both supplied.
- single-sample covariance shape: x=[[3,-4,1]], eye3, cov [2,-3,1] supplied as 1-D vs (k,1) for threshold and omp
  (exact).
- lars / lasso_lars: fixtures drop-and-reentry (RandomState(120), 4th draw of 5x7 dict / 1x7 x; precondition: the
  lasso path drops a variable and re-enters it), underdetermined 5x4/k7, determined 7x25/k5, single-sample,
  singleton, positive-endpoint, zero, dependent, tie. Modes (algorithm, alpha, positive, max_iter, n_nonzero):
  lars default; lars min(k,3); lasso_lars default; (.35,positive,1000); (.35,1 step); (.35,positive,0 steps);
  (10.,1000); lars k+1 (oversized, skipped for underdetermined: Float32 pivots are round-off sensitive);
  drop-and-reentry adds lasso_lars alpha .5/.04/0. Each with (use_gram, use_cov) in {(F,F),(T,T)}, split=use_gram.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- threshold: Float32 2e-6, Float64 2e-12. lasso_cd: exact when max_iter == 0, else Float32 2e-5, Float64 3e-8.
- omp: Float32 2e-5, Float64 2e-12. lars/lasso_lars: Float32 1e-4, Float64 2e-10. covariance-shape cases: exact.

Native side: tests/decomposition/sparse_coding/driver.mojo;
helpers tests/decomposition/support/decomposition_testing.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/decomposition/sparse_coding/parity.py`.
"""
