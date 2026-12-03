"""UNIMPLEMENTED parity test: string class labels through nested LDA and QDA pipelines.

Intent: compare Moxie nested pipelines `StandardScaler -> Pipeline(StandardScaler -> LDA|QDA)` with sklearn
`LinearDiscriminantAnalysis` / `QuadraticDiscriminantAnalysis` in `make_pipeline`. Checks `classes_` at each
level, predictions, `predict_proba` column order, and clone/refit class updates with string labels.

Scenarios:
- X = 12 rows, three clusters of 4 (`[-3,0],[-2,1],[-4,1],[-3,3]`, `[0,0],[2,1],[1,2],[0,3]`,
  `[4,0],[5,1],[3,1],[4,3]`), Float64
- labels `repeat(["zebra","ant","yak"], 4)` (sorted order differs from appearance order);
  replacement `repeat(["dog","bee","dog"], 4)` (2 classes)
- stages: estimator, direct (inner pipeline), nested (outer), predictions, clone (fit on replacement),
  original (unchanged after clone), refit (in place on replacement)

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes and predictions: exact; probabilities: atol 1e-12

Native side: tests/pipeline/test_discriminant_classes.mojo (`result|` probability sections lda/qda plus
`<name> <stage> labels...` lines)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/discriminant_classes_parity.py`.
"""
