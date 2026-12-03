"""UNIMPLEMENTED parity test: independently routed multimetric scorers over calibration CV and search.

Intent: `CalibratedClassifierCV(GaussianNB, cv=2)` under metadata routing, scored by several
`make_scorer(accuracy_score)` scorers that each request `sample_weight` under a different alias, compared with
`sklearn.model_selection.cross_validate`, `GridSearchCV` and `RandomizedSearchCV` (multimetric `scoring`
dict, `refit=<name>`). Checks numerical agreement of per-fold train/test scores and refit scores, and the
routing error contract.

Scenarios:
- data: 30 rows, `labels = rows % 3`, `X = column_stack((2*labels + rows%7, rows%5 - labels))`;
  params `sample_weight = 1 + (rows*5)%11`, `training_weight = 1 + (rows*2)%7`, `first_weight = 1 + (rows*7)%13`
- base `GaussianNB().set_fit_request(sample_weight="training_weight")`; calibrator
  `set_fit_request(sample_weight=True).set_score_request(sample_weight="estimator_score_only")`
- scorers: `first` -> "first_weight", `second` -> "training_weight", `plain` -> False
- targets: Float64 X with `5*labels - 7`; Float32 X with `(1<<54) + labels`; Float32 X with string labels
- cv: `KFold(3, shuffle=True, random_state=17)` and default (None); `return_train_score=True`,
  `error_score="raise"`; aliases must give observably different scores (`test[::3] != test[1::3]`)
- Float64 case only: `GridSearchCV({"method": ["sigmoid"]}, refit="first")` and
  `RandomizedSearchCV(n_iter=1, random_state=17, refit="second")`; `search.score` equals the refit scorer
  on `best_estimator_`; weighted refit scores (first vs second) must differ
- old-pin search behaviour: `grid.score(..., first_weight=...)` / `random.score(..., training_weight=...)` /
  `grid.score(..., sample_weight=...)` raised TypeError; scorer with length-1 weight raises ValueError
  (re-check what 1.9.1 does for routed `score` kwargs)
- errors: unrequested extra param "estimator_score_only" in `params` -> TypeError naming it; scorer with
  `sample_weight=None` request while weights are passed -> `UnsetMetadataPassedError`

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- all scores atol=2e-15, rtol=0 (fold means may sum in a different order)

Native side: tests/calibration/test_cv_multimetric_routing.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/calibration/check_cv_multimetric_routing.py`.
"""
