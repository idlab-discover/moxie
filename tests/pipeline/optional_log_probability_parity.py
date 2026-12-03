"""UNIMPLEMENTED parity test: `predict_log_proba` routing in optional-target pipelines with probe estimators.

Intent: compare Moxie `Pipeline.predict_log_proba` metadata routing of transform `copy` aliases (direct and
nested) with sklearn `Pipeline` under `enable_metadata_routing=True`, using scalar probe estimators so every
routed value shows up in the output. Checks exact values and the error contract.

Scenarios:
- probe `CopyTransform(mutable=False)`: `transform(X, copy=None)` returns `2X` for None, `2X + 100` for
  copy=True (`+10` when mutable), `2X + 200` for copy=False; raises `ValueError` on negative input
- probe `LogProbabilityProbe`: `fit` stores X; `predict_log_proba(X) = -10*X - seen_`
- direct = `make_pipeline(CopyTransform().set_transform_request(copy="first_copy"), probe)`; unfitted call
  raises `NotFittedError`; fit on scalar 5; outputs for input 1: plain, `first_copy=False`, `first_copy=True`
- nested = `Pipeline([("identity", "passthrough"), ("middle", make_pipeline(CopyTransform("first_copy"),
  make_pipeline(CopyTransform(mutable=True, "second_copy"), probe)))])`: `first_copy=True,
  second_copy=False`; inner only `second_copy=True`
- errors: unknown key -> `TypeError`; transform failure propagates `ValueError`; a step requesting
  `copy=False` (not an alias) and passing `copy` -> `TypeError`; request `None` + `copy` passed ->
  `UnsetMetadataPassedError`

Tolerances:
- exact

Native side: tests/pipeline/test_pipeline_probability.mojo (section `optional_log_probability`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/optional_log_probability_parity.py`.
"""
