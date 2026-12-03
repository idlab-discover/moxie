"""UNIMPLEMENTED parity test: dense TfidfVectorizer + ComplementNB row of the 20 Newsgroups gallery.

Intent: check Moxie's `TfidfVectorizer` -> `ComplementNB` pipeline on real documents against the sklearn
gallery
example `examples/text/plot_document_classification_20newsgroups.py` (ComplementNB row):
`make_pipeline(TfidfVectorizer(sublinear_tf=True, max_df=0.5, min_df=5, stop_words="english"),
ComplementNB(alpha=0.1)).fit(train.data, train.target)`. Compared: fitted vocabulary (`get_feature_names_out`,
exact order), `classes_`, test `predict`, test accuracy (`score`) and `predict_proba`.

Scenarios:
- categories ["alt.atheism", "comp.graphics", "sci.space", "talk.religion.misc"]; expect 2034 train / 1353
  test documents and target_names equal to that list
- corpus: sklearn `fetch_20newsgroups(data_home=..., subset=train|test, categories=..., shuffle=True,
  random_state=42, remove=("headers", "footers", "quotes"))`, written for the runner as UTF-8 TSV lines
  `<label>\t<document>` with tab/CR/LF in documents replaced by spaces (all delimit words under the default
  token pattern); read natively by tests/naive_bayes/composition/text_corpus.mojo (this replaces the deleted
  helper tests/naive_bayes/composition/text_corpus.py)
- runner invoked as `<runner> <train.tsv> <test.tsv>`; emits one `vocabulary\t...` line and a "complement_nb"
  result with exactly classes, predictions, probabilities, accuracy

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- vocabulary, classes, predictions, accuracy: exact
- probabilities: atol 1e-11

Native side: tests/naive_bayes/composition/test_text_document_classification.mojo (uses text_corpus.mojo)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show
c20b35f3:tests/naive_bayes/composition/text_document_classification_parity.py` (corpus helper: `git show
c20b35f3:tests/naive_bayes/composition/text_corpus.py`).
"""
