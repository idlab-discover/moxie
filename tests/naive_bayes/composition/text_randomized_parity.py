"""UNIMPLEMENTED parity test: RandomizedSearchCV over a dense text Pipeline on 20 Newsgroups.

Intent: check Moxie's native randomized search over `TfidfVectorizer` -> `ComplementNB` against sklearn
`RandomizedSearchCV(make_pipeline(TfidfVectorizer(), ComplementNB()), grid, n_iter=40, random_state=0,
cv=StratifiedKFold(5), n_jobs=1, error_score="raise")`: identical sampled candidates (same `ParameterSampler`
draw order), per-split and mean/std test scores, ranks, `best_index_`, `best_score_`, refit test accuracy,
winner vocabulary size, `classes_`, test `predict` and `predict_proba`.

Scenarios:
- grid: tfidfvectorizer__max_df (0.2, 0.4, 0.6, 0.8, 1.0), __min_df (1, 3, 5, 10), __ngram_range ((1,1),
  (1,2)), __norm ("l1", "l2"), complementnb__alpha `np.logspace(-6, 6, 13)`; candidates encoded as [alpha,
  max_df, min_df, ngram upper, norm 1|2] (same encoding as text_grid_parity)
- categories ["alt.atheism", "talk.religion.misc"]; expect 857 train / 570 test documents
- corpus: sklearn `fetch_20newsgroups(data_home=..., subset=train|test, categories=..., shuffle=True,
  random_state=42, remove=("headers", "footers", "quotes"))`, written for the runner as UTF-8 TSV lines
  `<label>\t<document>` with tab/CR/LF in documents replaced by spaces (all delimit words under the default
  token pattern); read natively by tests/naive_bayes/composition/text_corpus.mojo (this replaces the deleted
  helper tests/naive_bayes/composition/text_corpus.py)
- runner invoked as `<runner> <train.tsv> <test.tsv>`, result "text_randomized" with exactly the keys above

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- candidates: rtol 1e-15 (native grid uses decimal alpha literals, NumPy evaluates logspace)
- means, std_scores, best_score: atol 2e-16
- probabilities: atol 1e-11
- everything else (split scores, ranks, best_index, test_score, vocabulary size, classes, predictions): exact

Native side: tests/naive_bayes/composition/test_text_randomized.mojo (uses text_corpus.mojo and
text_search_support.mojo)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/naive_bayes/composition/text_randomized_parity.py` (it
reused candidate encoding from text_grid_parity.py and the corpus helper text_corpus.py).
"""
