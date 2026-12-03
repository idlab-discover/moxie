"""UNIMPLEMENTED parity test: raw elastic-net coordinate-descent kernel versus scikit-learn's `_cd_fast`.

Intent: numerical agreement of Moxie's dense coordinate-descent engine (coefficients, duality gap, iteration count)
with `sklearn.linear_model._cd_fast.enet_coordinate_descent(w, alpha, beta, X(Fortran), y, max_iter, tol,
RandomState(0), positive=False)` on the same warm-start vector, covering the residual/screening update path.
Note `_cd_fast` is private; check its 1.9.1 signature/return tuple (old pin returned (w, gap, tol, n_iter)).

Scenarios:
- numpy default_rng(53); Float64 and Float32; (n,p) in (1,1), (7,12), (30,5); (alpha l1, beta l2) in (0,0), (0,.3),
  (.2,0), (.2,.3), (100,0); max_iter 1 and 1000; tol 1e-4; positive False; random normal X, y, initial coef.
- Native must not report an error for any case. Reference warnings ignored.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- coef and gap: rtol t, atol t * max(1, sum(y^2)); t = 1e-8 (Float64), 3e-4 (Float32).
- iteration count exact for Float64 only.

Native side: tests/linear_model/coordinate_engine/parity_driver.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/coordinate_engine/parity.py`.
"""
