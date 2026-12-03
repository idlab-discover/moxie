"""UNIMPLEMENTED parity test: string class labels through nested discrete Naive Bayes pipelines.

Intent: compare Moxie `MinMaxScaler -> Pipeline(MinMaxScaler(feature_range=(0,4)) -> NB)` with sklearn
`make_pipeline` for `BernoulliNB`, `CategoricalNB`, `ComplementNB`, `MultinomialNB`. Checks `classes_` at
each level, `predict_proba` column order, and clone/refit class updates.

Scenarios:
- X = `[[4,1],[0,4],[1,0],[3,1],[1,4],[2,0]]` Float64; labels `zebra, ant, yak, zebra, ant, yak`;
  replacement `cat, bee, cat, cat, bee, cat`
- stages: estimator, direct (inner pipeline), nested (outer), clone (fit on replacement), original
  (unchanged after clone), refit (in place)

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes: exact; probabilities: atol 1e-12

Native side: tests/pipeline/test_naive_bayes_classes.mojo (`result|` probability sections per estimator plus
`<name> <stage> labels...` lines)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/naive_bayes_classes_parity.py`.
"""
