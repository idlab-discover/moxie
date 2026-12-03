"""UNIMPLEMENTED parity test: routed weighted accuracy for native-label calibration inside a Pipeline.

Intent: check that Moxie routes an aliased evaluation weight through `Pipeline.score` into
`CalibratedClassifierCV(GaussianNB, cv=2).set_score_request(sample_weight="evaluation_weight")` and yields the
same weighted accuracy as sklearn `make_pipeline(StandardScaler(), cal).score(...)` under
`enable_metadata_routing=True`.

Scenarios (data: 24 rows, codes = r%2, X = [12*codes + r%3, r%5], fit unweighted):
- labels Int64 [2**53, 2**53+1] and UTF-8 ["ant", "zèbre"]
- score on X[:4] against vocabulary[[1, 1, 0, 1]] with evaluation_weight [5, 1, 1, 1]
- sklearn's `score` also routes a default sample_weight, so the old test resolved the alias via
  `process_routing(parent, "score", evaluation_weight=...)`, asserted it resolved to the weights, then scored
  with `sample_weight=True` request and the resolved weights

Comparison:
- exact

Native side: tests/naive_bayes/calibration/test_typed_score_routing.mojo (prints two scores, Int64 then UTF-8)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/naive_bayes/calibration/typed_score_parity.py`.
"""
