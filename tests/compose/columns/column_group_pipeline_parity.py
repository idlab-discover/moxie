"""UNIMPLEMENTED parity test: predictive `Pipeline(ColumnTransformer, Ridge)` with grouped routing vs scikit-learn.

Intent: Moxie `make_pipeline(columns, Ridge())` over the grouped mixed table must match scikit-learn's
`Pipeline`/`Ridge` under metadata routing: `groups` routed to `TargetEncoder(cv=GroupKFold(3))` so Ridge trains on
cross-fitted (leak-free) encodings, aliased scaler weights and branch copy flags change predictions, invalid
metadata raises without corrupting fitted state, clone and refit behave identically. Feature names and
`output_indices_` of the column step must match.

Scenarios:
- data and `columns` exactly as in `column_group_routing_parity.py` (same train/test/y/groups, `CopyProbe` with
  `copy="branch_copy"`, scaler `sample_weight="scale_weight"`).
- fit(train, y, groups) -> predict(test), columns.transform(train), Ridge coef_; coefficients must differ from
  Ridge fit on full-data encodings (leak check).
- errors: unknown metadata kwarg -> TypeError; groups of wrong length -> ValueError; with branch_copy+weights, each
  of unknown_copy/unknown_weight/unknown_groups -> TypeError.
- clone(model).fit -> predict; grouped+weighted (scale_weight=1..6) predict; branch_copy=False/True predictions
  differ; joint coefficients; refit on 2*y.
- native labels: prediction, training_inference, coefficients, after_invalid (== prediction), clone, refit,
  grouped_weighted, empty_copy (== grouped_weighted), joint_false, joint_true, joint_coefficients,
  joint_after_invalid (== joint_true).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- training_inference one-hot block (2:5) exact; after_invalid/empty_copy/joint_after_invalid exactly equal to
  their native counterparts; everything else atol=rtol=1e-12 (Float64 reductions and Ridge solve).

Native side: tests/compose/columns/column_group_pipeline.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/columns/column_group_pipeline_parity.py`.
"""
