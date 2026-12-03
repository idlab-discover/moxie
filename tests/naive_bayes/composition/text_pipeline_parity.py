"""UNIMPLEMENTED parity test: weighted dense text Pipelines feeding Multinomial/Complement Naive Bayes.

Intent: check Moxie text pipelines with sample weights against sklearn: `classes_`, query `predict`, weighted
`feature_count_` of the final NB step, `predict_proba`, and `predict_log_proba` where the native side emits
it.

Scenarios:
- train: "Green tea tea mint", "Roasted coffee bean", "green tea leaf", "coffee bean roast", "ginger tea
  leaf", "black coffee roast"; labels int64 [9, -3, 9, -3, 9, -3]; weights [1, 2, 1, 1, 3, 1]
- query: "green tea", "coffee coffee", "unseen", "tea coffee"
- "multinomial_counts": `make_pipeline(CountVectorizer(), MultinomialNB())` fitted with
  `multinomialnb__sample_weight=weights` (step-prefixed fit params, routing off)
- "complement_tfidf": `make_pipeline(CountVectorizer(), TfidfTransformer(),
  ComplementNB().set_fit_request(sample_weight="training"))` fitted with `training=weights` under
  `enable_metadata_routing=True`
- native emits exactly these two cases

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions: exact
- feature counts: atol 1e-14
- probabilities, log probabilities: atol 1e-13

Native side: tests/naive_bayes/composition/test_text_pipeline.mojo

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/naive_bayes/composition/text_pipeline_parity.py`.
"""
