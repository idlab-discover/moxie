"""UNIMPLEMENTED parity test: joint routing through transformer-only `Pipeline.fit` on grouped mixed tables.

Intent: Moxie `make_pipeline(columns, StandardScaler)` fitted with `groups`, two aliased sample weights and a
branch copy flag must match scikit-learn's `Pipeline.fit` + `transform` under metadata routing; the final scaler
must be fitted on the cross-fitted training projection (its mean differs from a full-data fit).

Scenarios:
- data and `columns` as in `column_group_routing_parity.py` (scaler `scale_weight`, `CopyProbe` `branch_copy`);
  final = StandardScaler().set_fit_request(sample_weight="final_weight").
- grouped fit -> transform(test); weighted (groups, scale_weight=1..6, final_weight=6..1); branch_copy=False and
  True with weights; outputs pairwise differ; clone fit with branch_copy=True.
- native labels: grouped, empty_weights (== grouped), weighted, copy_false, copy_true,
  after_invalid (== copy_true), clone.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- empty_weights/after_invalid exactly equal to native counterparts; all outputs atol=rtol=1e-12 (weighted scaling
  and smoothed category means are Float64 reductions).

Native side: tests/compose/columns/column_group_transformer_fit.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/columns/column_group_transformer_fit_parity.py`.
"""
