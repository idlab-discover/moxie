"""UNIMPLEMENTED parity test: GridSearchCV over a dense raw-document text Pipeline, with and without fit weights.

Intent: check Moxie's native grid search with cross-validation and refit over `TfidfVectorizer` ->
`ComplementNB` on raw documents against sklearn `GridSearchCV(make_pipeline(TfidfVectorizer(),
ComplementNB()), grid, cv=3, error_score="raise")`: candidate order, per-split test scores, mean scores,
ranks, `best_index_`, `best_score_`, winner vocabulary size, `classes_`, query `predict` and `predict_proba`.

Scenarios:
- documents (12, labels int64 [9, -3] * 6): "common green tea mint", "common roasted coffee bean", "common
  green tea leaf", "common dark coffee roast", "common leaf green tea", "common bean dark coffee", "common
  green tea roasted coffee", "common dark coffee green tea", "common ginger green tea", "common dark coffee
  cocoa", "common green tea garden", "common dark coffee kitchen"
- query: "green tea", "dark coffee", "unseen", "tea coffee"
- grid (32 candidates): complementnb__alpha [0.01, 2.0], tfidfvectorizer__max_df [0.75, 1.0], __min_df [1, 2],
  __ngram_range [(1,1), (1,2)], __norm ["l1", "l2"]; candidates encoded as [alpha, max_df, min_df, ngram
  upper, norm 1|2]
- "text_grid": unweighted, must produce non-trivial ranking (more than one distinct rank)
- "weighted_text_grid": fit param complementnb__sample_weight = [1, 2, 1, 3, 2, 1, 4, 1, 1, 2, 1, 1]
- native emits exactly these two cases with exactly the keys above

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- probabilities: atol 1e-13
- everything else: exact

Native side: tests/naive_bayes/composition/test_text_grid.mojo (uses text_search_support.mojo)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/naive_bayes/composition/text_grid_parity.py`.
"""
