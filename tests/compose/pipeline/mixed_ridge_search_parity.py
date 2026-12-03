"""UNIMPLEMENTED parity test: dense and mixed-table Ridge pipeline `cross_val_score`/`GridSearchCV`.

Intent: Moxie `cross_val_score` and `GridSearchCV` over a `Pipeline` ending in `Ridge` must match scikit-learn:
per-fold scores, per-candidate split test scores, `best_index_`, best alpha, `best_score_` and refit
predictions. Previously reused the oracle handles from tests/compose/columns/mixed_parity.py.

Scenarios:
- cv = KFold(n_splits=3) (unshuffled), error_score="raise"; grid {"ridge__alpha": [25.0, 1.0, 0.1]}.
- scaled_ridge_search: Pipeline([("scale", StandardScaler()), ("ridge", Ridge())]); train 9x2
  [[10,0],[20,1],[30,0],[40,3],[50,2],[60,1],[70,0],[80,4],[90,2]], y=[1,5,4,12,11,9,10,20,17],
  test [[15,2],[95,1]].
- mixed_ridge_search: make_pipeline(ColumnTransformer([("num", make_pipeline(SimpleImputer(median),
  StandardScaler()), [age, count]), ("cat", OneHotEncoder(dense, ignore), [color])]), Ridge()); 9-row train with
  NaN ages, int64 counts, object colors (green appears only once -> unseen in some folds); test has "new" color;
  y=[2,-1,5,7,0,-2,12,8,14].
- outputs: cv, candidate_scores (candidates x 3 splits), best_index, best_alpha, best_score, predict.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- best_index and best_alpha exact; others atol=rtol=1e-12 (Float64 reductions, Cholesky solve, fold averaging).

Native side: tests/compose/pipeline/scaled_ridge_search.mojo, tests/compose/pipeline/mixed_ridge_search.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/pipeline/mixed_ridge_search_parity.py`.
"""
