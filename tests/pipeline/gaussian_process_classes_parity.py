"""UNIMPLEMENTED parity test: classes and probabilities of nested GaussianProcessClassifier pipelines.

Intent: compare Moxie `StandardScaler -> Pipeline(StandardScaler -> GaussianProcessClassifier(optimizer=None))`
with the same sklearn `make_pipeline` composition. Checks `classes_` at each level, predictions,
multiclass `predict_proba`, and clone/refit class updates.

Scenarios:
- `X = arange(-4, 5).reshape(-1,1)` Float64; labels `repeat([9,-7,2], 3)` (3 classes, unsorted);
  replacement `repeat([4,-2], [4,5])` (binary)
- stages: estimator_classes, inner_classes, classes, predictions, clone_classes (clone fit on replacement),
  original_classes (unchanged), refit_classes (in place)

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes and predictions: exact; probabilities: atol 1e-10

Native side: tests/pipeline/test_gaussian_process_classes.mojo (section `gpc`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/gaussian_process_classes_parity.py`.
"""
