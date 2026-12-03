"""UNIMPLEMENTED parity test: grouped, metadata-routed `OutputCodeClassifier` over calibrated GaussianNB.

Intent: check that Moxie's `OutputCodeClassifier` wrapping `CalibratedNumericClassifierCV(GaussianNB,
cv=GroupKFold(3))` routes `groups` and aliased sample weights like sklearn
`OutputCodeClassifier(CalibratedClassifierCV(GaussianNB(), cv=GroupKFold(3)), code_size=2, random_state=17)`
under `config_context(enable_metadata_routing=True)`.
Compared: `classes_`, `predict`, the full `code_book_` (emitted as column, class, value; column-major), and
the positive-class `predict_proba` of every calibrated column estimator (columns whose code is constant are
not calibrators; assert 0 < calibrated rows < rows * n_columns).

Scenarios:
- data: 36 rows, label = row % 3, X = [((r*17)%29 + 11*label)/8, ((r*11)%19 + 9*((label+1)%3))/8],
  y = 7*label - 4 (classes -4, 3, 10), groups = row // 6
- base: `GaussianNB().set_fit_request(sample_weight="training_weight")`; calibrator
  `.set_fit_request(sample_weight="calibration_weight")`; training_weight = 1 + r%7, calibration_weight =
  1 + r%5
- "groups": fit(X, y, groups) only
- "joint": fit with groups + both weight aliases
- "pipeline": `make_pipeline(StandardScaler().set_fit_request(sample_weight="scaler_weight"), model)` with
  scaler_weight = training_weight; compare the last step on the scaler-transformed X

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions, codebook: exact
- calibrated probabilities: atol 1e-7, rtol 0 (native and sklearn sigmoid calibration finish at slightly
  different parameters)

Native side: tests/multiclass/test_output_code_grouped_fit.mojo (printed `case key values...` records)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/multiclass/output_code_grouped_fit_parity.py`.
"""
