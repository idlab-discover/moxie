"""UNIMPLEMENTED parity test: pseudoinverse, log-determinant and alpha-zero inverse on singular boundaries.

Intent: Moxie's private `pinvh`, log-determinant and Float64 dense inverse (graphical alpha=0 path) agree
with `scipy.linalg.pinvh` / `numpy.linalg.slogdet` / `scipy.linalg.inv` on exact-domain and well-conditioned
fixtures, and gate singularity/sign exactly. Ill-conditioned fixtures are observations only (forward and
scaled backward errors, cross-evaluated determinants of each side's precision, exact rational determinant
sign via Fraction elimination); finite/-inf disagreement there is recorded, not passed.
No scikit-learn reference was used (SciPy/NumPy only); needs no sklearn reference.

Scenarios (Float32 and Float64):
- identity, zero, rank_one (ones), zero_pivot [[0,1],[1,0]], negative diag[1,-2], indefinite diag[-1,-2,3],
  diagonal_rank diag[1,0,2], pinvh cutoff_below diag[1,eps] / cutoff_above diag[1,4eps].
- near-{-1,0,1}-{1,4,32}: [[1,1],[1,1+d]] with d = dir*steps*eps, logdet must equal log(d) or -inf exactly.
- seed 88, n in {3,5,8}: spd (Z.T Z + I, gated); gram-rank (rank-deficient Gram) and
  conditioned (q diag(geomspace(1,eps)) q.T) -> observation only.
- Float64 audit-spd: cov of normal(30,3) seed 310 with col1 = col0 + 1e-7 noise (SciPy picks Cholesky).

Tolerances:
- pinvh: Float32 rtol 5e-6 / atol 5e-7, Float64 2e-12 / 2e-14; logdet 3e-7; inverse 2e-12 / 2e-14;
  audit-spd inverse 2e-8 (public audit tolerance, not cond*eps); inverse failure must coincide.

Native side: tests/covariance/singular_driver.mojo

Reimplement against NumPy/SciPy in the pixi env (no sklearn reference needed).
Previous implementation: `git show c20b35f3:tests/covariance/singular_boundaries.py`.
"""
