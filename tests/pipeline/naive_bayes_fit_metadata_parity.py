"""UNIMPLEMENTED parity test: separately routed StandardScaler and GaussianNB weights, incl. threshold tuning.

Intent: compare Moxie `make_pipeline(StandardScaler, GaussianNB)` with per-step `sample_weight` aliases, and the
same pipeline wrapped in `FixedThresholdClassifier` and `TunedThresholdClassifierCV` (with a routed scorer
weight), against sklearn under `enable_metadata_routing=True`. Checks classes, predictions, scaler `mean_`,
`class_count_`, probabilities, selected thresholds, threshold grids, CV scores, and routing errors.

Scenarios:
- dtypes Float32 and Float64; `i=arange(12)`, `y = -2 if i even else 7`, `X=[i%4 + i%2, (7i)%13]`,
  `scale = 1 + i%3`, `train = (1 + i%5)/2`, `score_weights = 1 + (3i)%7`
- scaler requested `True` only -> `sample_weight` raises `UnsetMetadataPassedError`; aliases
  `scale_weights` / `train_weights`; unknown key `typo=` -> `TypeError`; 2-D `train_weights` -> `ValueError`
- `FixedThresholdClassifier(model, threshold=0.7)` with both aliases: predictions, probabilities
- `TunedThresholdClassifierCV(model, thresholds=11, scoring=make_scorer(accuracy_score)
  .set_score_request(sample_weight="score"), random_state=42, store_cv_results=True)` with
  (`cv=3, refit=True`) "tuned" and (`cv=0.5, refit=False`) "held_out": `best_threshold_`,
  `cv_results_["thresholds"]`, `cv_results_["scores"]`, predict, predict_proba
- tuner nested in a parent `make_pipeline(StandardScaler().set_fit_request(sample_weight="outer_weights"),
  tuner(cv=3))`: predictions and cv scores
- partial metadata: only `scale_weights` (class counts unweighted), only `train_weights` (scaler mean
  unweighted); shared `sample_weight=True` on both steps (class counts)

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions, class counts: exact
- means, probabilities, thresholds: Float32 atol 2e-6 (standardization and Gaussian statistics round in the
  feature dtype), Float64 atol 1e-12; held-out CV scores: atol 1e-12

Native side: tests/pipeline/test_naive_bayes_fit_metadata.mojo (sections `float32`, `float64`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/naive_bayes_fit_metadata_parity.py`.
"""
