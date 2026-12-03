"""UNIMPLEMENTED parity test: mixed `OrdinalEncoder` and multiclass `TargetEncoder` columns in `ColumnTransformer`.

Intent: Moxie `ColumnTransformer` combining `OrdinalEncoder` and `TargetEncoder` with many cv forms must match
`sklearn.compose.ColumnTransformer` exactly: fit_transform values (cross-fitted, multiclass target -> one column
per class), transform of unseen/None categories, state preserved after a failed refit, feature names, spans and
the exact ordered `UserWarning` texts emitted during fit.

Scenarios:
- train: color=object[red,blue,amber,blue,red,amber], age=[10..60]; test (reordered): age=[15,35,55],
  color=[green,None,red]; y=tile([0,1,2],2) with y[3]=1 (multiclass).
- transformers on [color]: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1);
  TargetEncoder(smooth=0., cv=list(StratifiedKFold(2).split)) (explicit split list);
  TargetEncoder(target_type="continuous", cv=None, shuffle=False); TargetEncoder(cv=LeaveOneOut());
  TargetEncoder(cv=LeavePOut(1)); TargetEncoder(cv=PredefinedSplit([0,1,0,1,0,1]));
  TargetEncoder(cv=RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=0));
  ("numeric", "passthrough", [age]).
- native labels: fit; transform, after_failed_refit, after_fit (all == transform(test)); name|, span|, warning|
  lines.

Tolerances:
- exact (values, names, spans and warnings).

Native side: tests/compose/columns/mixed_encoders.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/columns/mixed_encoders_parity.py`.
"""
