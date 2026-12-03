"""UNIMPLEMENTED parity test: aggregate `score` of borrowed Pipeline slices.

Intent: compare Moxie `score` on pipeline slices (supervised `pipe[:]`, unsupervised prefix `pipe[:-1]` ending
in KMeans, full slice ending in KernelDensity) with sklearn slicing, with and without `sample_weight`, and
check that a slice taken before a parent refit sees the refit.

Scenarios:
- Float64; X = 9 rows `[[-6,-3],[-5,-2],[-4,-3],[-3,-2],[3,3],[4,2],[5,3],[6,2],[0,9]]`,
  query `[[-4,-2],[5,2],[0,18]]`, y = `[-2]*4 + [7]*5`, truth `[7,-2,7]`, weights `[1,4,1]`
- classifier `make_pipeline(StandardScaler(), StandardScaler(with_mean=False), LogisticRegression())`, slice
  `pipe[:]`: ordinary accuracy, weighted accuracy, weighted after parent refit on `5 - y`
  (guards: ordinary != weighted != refitted)
- unsupervised `make_pipeline(StandardScaler(), KMeans(2, init=[[-1,-1],[1,1]], n_init=1), KernelDensity())`:
  prefix `[:-1]` score (ordinary, weighted) and full `[:]` density score

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classifier scores: exact
- unsupervised scores: atol 1e-12 (scaling, distance and log reductions)

Native side: tests/pipeline/test_pipeline_slice_score.mojo (sections classifier, unsupervised)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/slice_score_parity.py`.
"""
