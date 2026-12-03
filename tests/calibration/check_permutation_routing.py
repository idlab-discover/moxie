"""UNIMPLEMENTED parity test: routed calibration weights in `permutation_test_score`.

Intent: `CalibratedClassifierCV(GaussianNB, cv=2)` with independent fit/training/scoring weight aliases under
metadata routing vs sklearn `permutation_test_score(params=..., n_permutations=7, random_state=42)`. Checks
the unpermuted score, the 7 permutation scores and the p-value, plus the routing error contract.

Scenarios:
- data: 60 rows, `labels = rows % 3`, `X = column_stack((2*labels + rows%7, rows%5 - labels))` Float64;
  params `sample_weight = 1 + (rows*5)%11`, `training_weight = 1 + (rows*2)%7`, `scoring_weight = 1 + (rows*7)%13`
- base `GaussianNB().set_fit_request(sample_weight="training_weight")`; calibrator
  `set_fit_request(sample_weight=True).set_score_request(sample_weight="scoring_weight")`
- Float64 X, labels `5*labels - 7` (float), default folds
- Float32 X, string labels "éland"/"ant"/"yak", fixed `StratifiedKFold()` folds, explicit
  `make_scorer(accuracy_score).set_score_request(sample_weight="scoring_weight")`
- Float64 X, Int64 labels `(1<<54) + labels`, `StratifiedKFold(3, shuffle=True, random_state=17)`
- errors: unknown key `unknown_weight` in params -> TypeError naming it; calibrator fit request reset to None
  while `sample_weight` is passed -> `UnsetMetadataPassedError` mentioning sample_weight

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- scores atol=2e-15, rtol=0 (fold means may sum in a different order); p-value exact (a count)

Native side: tests/calibration/test_permutation_routing.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/calibration/check_permutation_routing.py`.
"""
