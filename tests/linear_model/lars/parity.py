"""UNIMPLEMENTED parity test: dense `lars_path` / `lars_path_gram` versus scikit-learn.

Intent: agreement of Moxie's least-angle path solver, driven from a design matrix (Gram None / True / "auto") or from
a precomputed (Gram, Xy, n_samples), with `sklearn.linear_model.lars_path(..., return_n_iter=True)` and
`lars_path_gram(...)`: alphas, active set (exact order), coefficient path or endpoint (return_path False), n_iter
(exact), number of ConvergenceWarnings (exact), and that sklearn keeps the input dtype for alphas/coefs.

Scenarios (RandomState(194); Float32 and Float64; defaults method lar, positive False, max_iter 500, alpha_min 0,
eps = float64 machine eps, return_path True):
- (n,p) in 1x1, 30x6, 9x5, 5x9 (wide); (method, positive) lar/F, lasso/F, lasso/T; return_path T/F;
  (max_iter, alpha_min fraction) in (0,0), (2,0), (12,.2), (12,2), plus (12,0) when n >= p; alpha_min =
  fraction * max(0, peak)/n with peak = max(Xy) if positive else max|Xy|. Each via lars_path_gram and via
  lars_path with Gram None, True, "auto".
- Orthogonal wide design eye(3,7), y [6,-3,1], Gram None/True/auto, lar and lasso (reproducible full-path endpoint).
- sklearn bug #7778 fixture (repeated drops and re-entry), lasso, Gram and design, return_path T/F:
  X.T rows = [.47299829,0,0,0,0], [.08239882,.85784863,0,0,0], [.30114139,-.07501577,.80895216,0,0],
  [-.01460346,-.1015233,.0407278,.80338378,0], [-.69363927,.06754067,.18064514,-.0803561,.40427291]
  (design is the transpose of this array), y = [-6.45006793,-3.51251449,-8.52445396,6.12277822,-19.42109366].
- Degenerate: zero design 2x3 with y ones; zero Gram 1x1 with Xy ones, n_samples 2, eps default and eps 1e-3.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- alphas and coefs rtol = atol = 2e-4 (Float32), 2e-10 (Float64); active, n_iter, warning count exact.

Native side: tests/linear_model/lars/gram.mojo (dense path contracts + differential driver, binary passed as argv[1]).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/lars/parity.py`.
"""
