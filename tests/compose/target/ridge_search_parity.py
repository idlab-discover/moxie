"""UNIMPLEMENTED parity test: `TransformedTargetRegressor(Ridge)` cross-validation and grid search vs scikit-learn.

Intent: Moxie `cross_val_score` and `GridSearchCV` over `TransformedTargetRegressor(regressor=Ridge(),
func=sqrt, inverse_func=square)` must match scikit-learn: fold scores, per-candidate split scores, `best_index_`,
best `regressor__alpha`, `best_score_`, `n_features_in_` and refit predictions.

Scenarios:
- X = [arange(9), [2,-1,3,-2,2,-3,1,0,4]] (9x2 Float64); y = [9,16,25,49,64,81,121,144,196] (perfect squares);
  test [[1.5,1],[4.5,-1],[8.5,2]].
- cv = KFold(n_splits=3), error_score="raise"; grid {"regressor__alpha": [25.0, 0.1, 1.0]}.
- native case "ridge_target_search": cv, candidate_scores, best_index, best_alpha, n_features, best_score, predict.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- best_index, best_alpha, n_features exact; cv, candidate_scores, best_score, predict atol=rtol=1e-12 (Ridge
  solve, inverse transform and R2 reductions).

Native side: tests/compose/target/ridge_search.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/target/ridge_search_parity.py`.
"""
