# SPDX-License-Identifier: BSD-3-Clause
"""Search a dense text Pipeline on raw documents with native cross-validation."""

from std.testing import assert_false, assert_raises

from numojo import array
from moxie.base import clone
from moxie.model_selection import ErrorPolicy, GridSearchCV
from moxie.pipeline import make_pipeline
from parity_io import ResultLine
from text_search_support import (
    Candidate, Classifier, Documents, NgramRange, TextSearchAdapter, Vectorizer,
    Weight, check_refit, emit_cv,
)

comptime TextGrid = GridSearchCV[TextSearchAdapter]


def main() raises:
    var documents: Documents = [
        "common green tea mint", "common roasted coffee bean",
        "common green tea leaf", "common dark coffee roast",
        "common leaf green tea", "common bean dark coffee",
        "common green tea roasted coffee", "common dark coffee green tea",
        "common ginger green tea", "common dark coffee cocoa",
        "common green tea garden", "common dark coffee kitchen",
    ]
    var labels = array[DType.int64]([9, -3, 9, -3, 9, -3, 9, -3, 9, -3, 9, -3], [12])
    var query: Documents = ["green tea", "dark coffee", "unseen", "tea coffee"]
    var grid: Dict[String, List[Candidate]] = {
        "complementnb__alpha": [Candidate(Float64(0.01)), Candidate(Float64(2.0))],
        "tfidfvectorizer__max_df": [Candidate(Float64(0.75)), Candidate(Float64(1.0))],
        "tfidfvectorizer__min_df": [Candidate(Int(1)), Candidate(Int(2))],
        "tfidfvectorizer__ngram_range": [
            Candidate(NgramRange(1, 1)), Candidate(NgramRange(1, 2)),
        ],
        "tfidfvectorizer__norm": [Candidate(String("l1")), Candidate(String("l2"))],
    }
    var model = make_pipeline(Vectorizer(), Classifier())
    var search = TextGrid(
        model, grid, TextSearchAdapter(), error_score=ErrorPolicy(True, 0),
    )
    with assert_raises(contains="NotFittedError"):
        _ = search.predict(query)
    _ = search.fit(documents, labels)
    assert_false(model.__sklearn_is_fitted__())
    assert_false(clone(search).__sklearn_is_fitted__())
    emit_results("text_grid", search, query)

    var fit_weights: Weight = [1.0, 2.0, 1.0, 3.0, 2.0, 1.0, 4.0, 1.0, 1.0, 2.0, 1.0, 1.0]
    _ = search.fit(documents, labels, fit_metadata=fit_weights^, score_metadata=None)
    emit_results("weighted_text_grid", search, query)
    with assert_raises(contains="one weight per document"):
        _ = search.fit(documents, labels, fit_metadata=Weight([1.0]), score_metadata=None)


def emit_results(name: String, search: TextGrid, query: Documents) raises:
    var results = search.cv_results_()
    ref winner = search.best_estimator_()
    check_refit(winner, search.best_params_())

    var output = ResultLine(name)
    emit_cv(output, results, search.n_splits_())
    output.integer("best_index", search.best_index_())
    output.scalar("best_score", search.best_score_())
    output.integer("vocabulary_size", len(winner.transformer.get_feature_names_out()))
    output.add("classes", search.classes_())
    output.add("predictions", search.predict(query))
    output.add("probabilities", search.predict_proba(query))
    output.emit()
