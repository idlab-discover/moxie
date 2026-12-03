"""UNIMPLEMENTED parity test: grouped mixed-table `ColumnTransformer` with metadata routing vs scikit-learn.

Intent: Moxie `ColumnTransformer` over a mixed table (numeric pipeline + `OneHotEncoder` + `TargetEncoder` with
`GroupKFold` cv) must match `sklearn.compose.ColumnTransformer` under `enable_metadata_routing=True`: cross-fitted
training encodings differ from `transform(train)`, `groups` reaches the target encoder's splitter, an aliased
`sample_weight` reaches the scaler and an aliased `copy` reaches a transform-time probe. Also checks
`get_feature_names_out()` and `output_indices_` (spans). This file also provided shared fixtures (data, the
`CopyProbe` test double, oracle classes) to the other `column_group_*_parity.py` tests.

Scenarios:
- train: count=[-4,0,7,0,13,3] (int), age=[10,nan,30,40,20,50], color=[red,blue,red,amber,blue,amber];
  test (reordered columns): age=[35,nan,15], color=[green,None,red], count=[0,-4,13]; y=[0,3,5,11,8,2];
  groups=repeat([g0,g1,g2],2); weights=1..6.
- model: ("num", make_pipeline(SimpleImputer(median), StandardScaler().set_fit_request(sample_weight=
  "scale_weight"), CopyProbe().set_transform_request(copy="branch_copy"), "passthrough"), [count, age]),
  ("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), [color]),
  ("target", TargetEncoder(target_type="continuous", cv=GroupKFold(3), smooth=1.0), [color]).
- `CopyProbe`: fit is a no-op; transform(X, copy=None) copies X and writes +10 (copy=True) / -10 (copy=False)
  into flat cell 1; passes feature names through.
- fit_transform(train, y, groups) (last column != transform(train) last column); refit then transform(test) equal;
  joint fit_transform with scale_weight + branch_copy False/True: target column unchanged, numeric column changes,
  cell [0,1] == -10 / +10; refit with joint metadata then transform(test).
- native output labels: parallel, serial, adapter_dense, default, configured (= training); inference,
  after_invalid_groups, after_fit (= inference); joint_parallel_false, joint_serial_true, joint_configured_false,
  joint_inference, joint_after_invalid. Feature names and spans exact.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- one-hot block (columns 2:5) exact; all outputs atol=rtol=1e-12 (scaling and smoothed category means are
  Float64 reductions).

Native side: tests/compose/columns/column_group_routing.mojo (with tests/compose/support/column_copy_probe.mojo).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/columns/column_group_routing_parity.py`.
"""
