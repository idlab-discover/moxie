"""UNIMPLEMENTED parity test: fold-local preprocessing Pipelines inside Naive Bayes calibration.

Intent: check Moxie `CalibratedClassifierCV` over `Pipeline(scaler, NB)` against sklearn: each fold refits its
own scaler (fold-local `StandardScaler.mean_` per calibrated classifier), metadata routing reaches the right
step, and `classes_`, `predict`, `predict_proba` on a query set agree, including frozen pipelines and Float32
paths.

Scenarios (data: 36 rows, label = i%2, X = [1.5*label + ((7i)%11)/4, ((5i)%13)/2 - label], y = 9 / -3 int64,
weights = 1 + i%5; query 5 rows [q/2, ((7q)%9)/2]):
- gaussian: cv=3, StandardScaler(sample_weight=False) + GaussianNB(sample_weight=True), routed sample_weight;
  also compare per-fold scaler means and weighted `class_count_`
- gaussian_scaler: per-fold scaler means of the above
- aliased_ensemble: scaler request "scaling" (1 + i%3), NB request "training" ((2 + i%7)/2), plus
  sample_weight
- shared_pooled: ensemble=False, Float32 X, scaler and NB both consume sample_weight
- list_weights: MinMaxScaler(clip=True) + MultinomialNB(sample_weight="training")
- native_numeric: as list_weights with Float32 X and Float32 labels, plus calibration sample_weight = w + 1;
  `classes_` stays float32
- multinomial: no routing, MinMaxScaler(clip=True) + MultinomialNB, isotonic, ensemble=False, Float32 X
- frozen_list: FrozenEstimator(StandardScaler+GaussianNB fitted on X, y), calibrated on X + 0.375 with weights
- frozen_array: FrozenEstimator(MinMaxScaler(clip=True)+MultinomialNB fitted on Float32 X / Float32 y),
  calibrated on Float32 X + 0.375 with weights
- native must emit exactly these case names

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions, weighted class counts: exact; scaler means atol 1e-14
- probabilities: Float64 cases atol 1e-7, Float32 cases (multinomial, shared_pooled, frozen_array,
  native_numeric) atol 2e-6

Native side: tests/naive_bayes/calibration/test_calibrated_nb_pipeline.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/naive_bayes/calibration/calibrated_nb_pipeline_parity.py`.
"""
