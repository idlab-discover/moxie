"""UNIMPLEMENTED parity test: dense KMeans grid search and cross-validation scores vs scikit-learn.

Intent: run Moxie `GridSearchCV`-style unsupervised search over `KMeans` (via the dense unsupervised search
adapter) and standalone `cross_val_score`, and compare against `sklearn.model_selection.GridSearchCV`,
`KFold` and `cross_val_score` with `sklearn.cluster.KMeans` (score = negative inertia). Checks winner
index/params, per-candidate mean/std/rank, all 15 per-fold test scores, refit predictions, refit score and
`inertia_`.

Scenarios:
- dtypes Float32 and Float64; X = 19 rows, `rows=arange(19)`,
  `col0 = 8*(rows%3) + (rows%7)*0.25`, `col1 = 3*(rows%3) + (rows%5)*0.125`
- `KMeans(n_clusters=3, n_init=1, random_state=0)`, grid `{"n_clusters": [2, 3, 4]}`, `error_score="raise"`,
  default 5-fold CV (3 candidates x 5 folds)
- standalone `cross_val_score(model, X)` (cv=5) and `cross_val_score(model, X, cv=3)`
- `best_index_`, `best_params_["n_clusters"]`, `best_score_`, `rank_test_score` (exact), `mean/std_test_score`,
  `split{j}_test_score`, `predict(X)` labels (compare as Int64; Moxie labels are Int64),
  `search.score(X)` and `best_estimator_.inertia_`

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32: rtol 2e-6, atol 2e-7 (inertia rounding); Float64: rtol 1e-12, atol 1e-12 (reduction order)
- indices, counts, ranks, labels: exact

Native side: tests/cluster/kmeans/search_driver.mojo (prints `<dtype> <kind> values...` records:
winner, candidate, fold, prediction, refit, cv5, cv3)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/cluster/kmeans/search_parity.py`.
"""
