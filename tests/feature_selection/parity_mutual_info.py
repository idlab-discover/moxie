"""UNIMPLEMENTED parity test: `mutual_info_classif` / `mutual_info_regression` scores and copy=False semantics.

Intent: Moxie `mutual_info_classif`, `mutual_info_regression` and `MutualInfoScorer` vs
`sklearn.feature_selection.mutual_info_classif` / `mutual_info_regression` with `random_state=42`: per-feature
scores, plus the post-call contents of X under `copy=False` (in-place scaling + seeded jitter must match
sklearn's mutated input). Serial and parallel (`n_jobs=2`) native output must be byte-identical.
Also served as the MI oracle for tests/feature_selection/parity_labels.py.

Scenarios:
- `RandomState(1729)`; Float32 and Float64; task {classif, regression} x discrete_features {"auto", True (X =
  randint(0,4)), mixed [1,3] (col 1 = arange%3, col 3 constant)} x n_neighbors {1, 3, 7}; X (24, 4); classif
  y = arange(24)%3, regression y = x0**2 + 0.1*noise.
- Edge cases per dtype: discrete X with constant column and (classif) a singleton label 9, k=3, discrete False;
  the same reversed in both axes passed as a negative-stride view with discrete mask [False, True, False], k=2;
  regression with zero column, 1e-18-scaled column, +1e4 offset column and Float64 y (mixed X/y dtypes), k=4;
  regression with 1e-18-scaled y, k=3.
- One-row discrete classification [[3, 0]], y [2], n_neighbors=999.
- `List[Scalar]` regression target through `MutualInfoScorer(classification=False, random_state=42)` for the
  auto/k=3 regression cases.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- rtol 1e-11, atol 2e-12 for scores and mutated inputs (Float32 inputs compared after widening; for Float64 the
  mutated reference X is compared). Serial vs parallel: exact.

Native side: generated driver only (builds/mutual-info-parity/parity.mojo, argv "serial"|"parallel"). Related
checked-in native test: tests/feature_selection/test_mutual_info.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_mutual_info.py`.
"""
