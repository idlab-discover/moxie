# Third-party notices

Moxie is licensed under the BSD 3-Clause License (`LICENSE`). Much of it is a
Mojo translation of scikit-learn and of reference code that scikit-learn,
NumPy and SciPy rely on. The translated portions remain under their original
licenses, whose full texts are in `LICENSES/`. No third-party binary is part of
the library; Python, scikit-learn, NumPy and SciPy are used only for
validation.

The Mojo packages moxie depends on (NuMojo, numax, Balsa, mojo-snappy) are
separate packages and ship their own license files.

## Upstream sources

| Upstream | Revision | License | Full text |
| --- | --- | --- | --- |
| scikit-learn | `4358542a1bd39af2e7e1cbace8b9fed067473c5b` | BSD-3-Clause | `LICENSES/scikit-learn.txt` |
| SciPy (including the Cephes routines it distributes) | 1.18.1, `e4e854eaa8f18d807cd3496028e257e36caa93cc` | BSD-3-Clause | `LICENSES/SciPy.txt` |
| NumPy | 2.5.3, `dd88c0c19b54ad9ed3533224221285bf0873249a`; random_projection: 2.3.3, `f2a77a76e08719556527e0819182073fe9b5f1c3` | BSD-3-Clause | `LICENSES/NumPy.txt` |
| NumPy random (Kevin Sheppard) | as NumPy | NCSA OR BSD-3-Clause | `LICENSES/NumPy-random.txt` |
| MT19937 / randomkit | as NumPy | BSD-3-Clause AND MIT | `LICENSES/MT19937.txt` |
| PCG64 | as NumPy | MIT | `LICENSES/PCG64.txt` |
| LAPACK | 3.12 | BSD-3-Clause-Open-MPI | `LICENSES/LAPACK.txt` |
| LIBSVM (scikit-learn's copy) | as scikit-learn | BSD-3-Clause | `LICENSES/LIBSVM.txt` |
| LIBLINEAR (scikit-learn's copy) | as scikit-learn | BSD-3-Clause | `LICENSES/LIBLINEAR.txt` |
| CPython | v3.14.7, `823f0323ee6ec1402088b73bce1a38473cac36dc` | PSF-2.0 | `LICENSES/CPython.txt` |
| Unicode Character Database | 16.0.0 | Unicode-3.0 | `LICENSES/Unicode.txt` |
| Intel x86-simd-sort | — | BSD-3-Clause | `LICENSES/x86-simd-sort.txt` |
| Intel SVML (via NumPy) | as NumPy | BSD-3-Clause | `LICENSES/Intel-SVML.txt` |
| OpenBLAS | `e0166008be8e466242aa76b2ff75ce3f0fbf574a` | BSD-3-Clause | `LICENSES/OpenBLAS.txt` |
| Treelite | 4.6.1, `e14222bfdf02cba3ece0f3692f3574711cab0fc2` | Apache-2.0 | `LICENSES/Treelite.txt` |

## What each package adapts

Every public estimator, function and parameter surface follows scikit-learn
at the revision above. In addition:

- `moxie._linalg`, `moxie._optimize`: dense factorizations, solvers, L-BFGS-B
  and NNLS translated from LAPACK and SciPy (vendored from mojo-linalg and
  mojo-optimize).
- `moxie.cluster`: KMeans fitting policy and greedy seeding
  (`sklearn/cluster/_kmeans.py`), BisectingKMeans (`_bisect_k_means.py`),
  Birch CF-tree insertion and splitting (`_birch.py`) and MeanShift
  (`_mean_shift.py`) from scikit-learn; agglomerative tree construction,
  cutting and pooling from scikit-learn together with SciPy's
  nearest-neighbor-chain and MST linkage; HDBSCAN and DBSCAN reductions follow
  NumPy; centroid relocation selection is a portable scalar adaptation of
  x86-simd-sort's argselect, matching NumPy's order.
- `moxie.cross_decomposition`: dense PLS/CCA and PLSSVD from
  `sklearn/cross_decomposition/_pls.py`.
- `moxie.ensemble`: forest summation order follows NumPy's pairwise reduction
  (`numpy/_core/src/umath/loops_utils.h.src`); histogram gradient boosting
  feature sampling uses NumPy's seeded PCG64 and shuffle protocol.
- `moxie.feature_extraction`: legacy codec tables (Big5/CP950, GBK/GB2312/
  GB18030, EUC-JP, Shift_JIS/CP932, Korean, ISO-8859) and
  canonical codec names from CPython's `Modules/cjkcodecs` and encodings;
  Windows code page mappings and Unicode word, case and name data from the
  Unicode Character Database.
- `moxie.isotonic`: weighted pooling order in PAVA follows SciPy; the Float64
  interpolation fallback and R² pairwise reduction follow NumPy.
- `moxie.neighbors`: NCA line search from SciPy.
- `moxie.neural_network`: the Float32 tanh polynomial and interval table from
  NumPy's `loops_hyperbolic.dispatch.cpp.src`, itself derived from Intel SVML's
  `svml_z0_tanh_s_la.s`; coefficient norms follow the OpenBLAS Haswell/Zen dot
  product reduction order; training-curves notebook configuration from
  scikit-learn's `examples/neural_networks/plot_mlp_training_curves.py`.
- `moxie.preprocessing`: SciPy's Cephes `ndtr`/`ndtri`/`erf`/`erfc`, `boxcox`
  and optimizer routines; NumPy percentile, moment and polynomial reductions.
- `moxie.random_projection`, `moxie.utils` (random): NumPy's legacy
  RandomState (MT19937 with randomkit seeding, Gaussian, binomial and
  selection algorithms) and scikit-learn's sampling helpers.
- `moxie.svm`: dense SMO and the LIBLINEAR optimizers from scikit-learn's
  bundled LIBSVM and LIBLINEAR.
- `moxie.tree`: `export_treelite` reproduces Treelite's scikit-learn import
  mapping (`src/model_loader/sklearn.cc`) and writes checkpoints through Balsa.
