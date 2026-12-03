"""UNIMPLEMENTED parity test: nested grouped calibration CV inside model selection.

Intent: `CalibratedClassifierCV(GaussianNB, cv=GroupKFold(2) requesting groups="inner_groups")` inside outer
`GroupKFold(3)` (groups="outer_groups") with routed calibration/train/score weights, compared with sklearn
`cross_validate` (return_estimator, return_indices), `cross_val_predict`, `GridSearchCV`,
`RandomizedSearchCV`, `validation_curve` and `learning_curve`. Checks fold scores, test indices, predicted
labels (native label types preserved), per-fold probabilities, best index/refit scores and default
stratified splits.

Scenarios:
- data: 36 rows, `label = rows % 2`, `X = column_stack((((rows*17)%29 + 5*label)/8, ((rows*11)%19 + 3*label)/4))`;
  params `outer_groups = rows//4`, `inner_groups = 2**53 + (rows//4 + rows%4)%9`,
  `calibration_weight = 1 + rows%5`, `train_weight = 1 + rows%7`, `score_weight = 1 + rows%11`
- label modes: float (`5*label - 2`), numeric (`2**53 + label`), uint64 (`2**63 + 4096 + label`),
  string ("ant"/"zebra"); string mode also compared against Float32 X
- numeric/uint64: default `StratifiedKFold()` test indices per fold, exact
- search/curves (float mode): `GridSearchCV({"method": ["sigmoid", "isotonic"]}, return_train_score=True)`,
  `RandomizedSearchCV({"method": ["isotonic"]}, n_iter=1, random_state=13)`; per-split train/test scores,
  `best_index_`, weighted `score`, grid refit `predict_proba`; `validation_curve(param_name="method")`;
  `learning_curve(train_sizes=[0.5, 1.0])` sizes exact

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- all scores atol=2e-15, rtol=0; indices, labels, sizes exact
- probabilities atol=1e-7, rtol=1e-7; string vs Float32 sklearn atol=6e-5 (calibration widens Float32 features;
  sklearn's Float32 GaussianNB/sigmoid path differs on these folds; fixture values are exact in both dtypes)

Native side: tests/calibration/test_grouped_model_selection.mojo (float mode),
tests/calibration/test_grouped_native_model_selection.mojo (argv mode numeric|uint64|string),
shared tests/calibration/grouped_search/__init__.mojo (`check_search`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/calibration/check_grouped_model_selection.py`.
"""
