"""UNIMPLEMENTED parity test: `predict_proba` of StandardScaler -> GaussianMixture pipelines.

Intent: compare Moxie pipelines ending in `GaussianMixture` with sklearn `make_pipeline(StandardScaler(),
GaussianMixture(...))`. Checks responsibilities for fit, nested, clone+refit, original, refit after
`set_params`, routed transform `copy` metadata, the capability surface, and the error contract.

Scenarios:
- dtypes Float32 and Float64; X = 9 rows `[[-6,-3],[-5,-2],[-4,-3],[-3,-2],[3,3],[4,2],[5,3],[6,2],[0,9]]`,
  query `[[-4,-2],[5,2],[0,0]]`
- `GaussianMixture(n_components=2, covariance_type="diag", reg_covar=0.15, tol=1e-6, random_state=0,
  weights_init=[0.5,0.5], means_init=[[-0.7,0],[0.7,0]], precisions_init=ones((2,2)))`
- pipeline has no `predict_log_proba` and no `classes_`; unfitted `predict_proba` raises `NotFittedError`
  (also on a fresh clone); wrong feature count raises `ValueError`
- nested `make_pipeline(StandardScaler(), clone(pipe))`; clone refit with `gaussianmixture__reg_covar=0.35`;
  original after clone; in-place refit with reg_covar 0.35 (must differ from fitted by > 1e-3)
- routing on: scaler `set_transform_request(copy="inner_copy")`, `predict_proba(q, inner_copy=False)`;
  empty metadata; outer scaler `copy=True` + inner alias; unknown key -> `TypeError`; after outer request
  reset to `None`, passing `copy` -> `UnsetMetadataPassedError`
- outputs keep the input dtype; each row sums to 1; the query is not mutated (`query_after` == query)

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- Float32: atol 2e-6; Float64: atol 2e-12 (scaler and EM arithmetic round per dtype); row sums same atol

Native side: tests/pipeline/test_pipeline_mixture_probability.mojo (sections `float32`, `float64`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/mixture_probability_parity.py`.
"""
