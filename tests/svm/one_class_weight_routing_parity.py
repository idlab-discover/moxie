"""UNIMPLEMENTED parity test: per-step `sample_weight` aliases in a StandardScaler -> OneClassSVM pipeline.

Intent: compare Moxie `make_pipeline(StandardScaler, OneClassSVM)` fit with separately aliased weights for the
scaler and the SVM against sklearn under `enable_metadata_routing=True`. Checks `fit(...).predict(X)` and
`fit_predict` labels, `support_` indices and `offset_`.

Scenarios:
- Float64; X = 9 rows `[[-6,-3],[-5,-2],[-4,-3],[-3,-2],[3,3],[4,2],[5,3],[6,2],[0,9]]`
- `StandardScaler().set_fit_request(sample_weight="scale_weight")`, `scale_weight = 1..9`
- `OneClassSVM(nu=0.6).set_fit_request(sample_weight="svm_weight")`, `svm_weight = [1..8, 0]` (zero weight
  on the outlier row)
- labels from `fit(X, **md).predict(X)` and `fit_predict(X, **md)`; `support_`; `offset_`

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- labels and support indices: exact
- `offset_`: rtol 2e-7, atol 2e-8

Native side: tests/svm/test_one_class_weight_routing.mojo (lines `label`, `support`, `offset`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/svm/one_class_weight_routing_parity.py`.
"""
