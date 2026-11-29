# SPDX-License-Identifier: BSD-3-Clause
"""Run the 20 Newsgroups text search with native dense features."""

from std.math import isfinite
from std.sys import argv
from std.testing import assert_equal, assert_true

from numojo import Item, Shape
from moxie.model_selection import ErrorPolicy, ParameterGrid, RandomizedSearchCV
from moxie.pipeline import make_pipeline
from parity_io import ResultLine
from text_search_support import (
    Candidate, Classifier, Documents, Labels, NgramRange, TextSearchAdapter,
    Vectorizer, check_refit, emit_cv,
)


def load_documents(path: String) raises -> Tuple[Documents, Labels]:
    var content: String
    with open(path, "r") as source:
        content = source.read()
    var documents = Documents()
    var targets = List[Int64]()
    for line in content.split("\n"):
        if line == "":
            continue
        var fields = line.split("\t")
        if len(fields) != 2:
            raise Error("Expected a label and document separated by a tab")
        targets.append(Int64(atol(fields[0])))
        documents.append(String(fields[1]))
    var labels = Labels(Shape(len(targets)))
    for i in range(len(targets)):
        labels[Item(i)] = targets[i]
    return (documents^, labels^)


def main() raises:
    var args = argv()
    if len(args) != 3:
        raise Error("Usage: text-randomized TRAIN.tsv TEST.tsv")
    var train = load_documents(String(args[1]))
    var test = load_documents(String(args[2]))
    var grid: Dict[String, List[Candidate]] = {
        "tfidfvectorizer__max_df": [
            Candidate(Float64(0.2)), Candidate(Float64(0.4)), Candidate(Float64(0.6)),
            Candidate(Float64(0.8)), Candidate(Float64(1.0)),
        ],
        "tfidfvectorizer__min_df": [
            Candidate(Int(1)), Candidate(Int(3)), Candidate(Int(5)), Candidate(Int(10)),
        ],
        "tfidfvectorizer__ngram_range": [
            Candidate(NgramRange(1, 1)), Candidate(NgramRange(1, 2)),
        ],
        "tfidfvectorizer__norm": [Candidate(String("l1")), Candidate(String("l2"))],
    }
    var alpha = List[Candidate]()
    for value in List[Float64]([
        1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6,
    ]):
        alpha.append(Candidate(value))
    grid["complementnb__alpha"] = alpha^

    var search = RandomizedSearchCV[TextSearchAdapter](
        make_pipeline(Vectorizer(), Classifier()), ParameterGrid[Candidate](grid^),
        TextSearchAdapter(folds=5), n_iter=40, random_state=0,
        error_score=ErrorPolicy(True, 0),
    )
    _ = search.fit(train[0], train[1])
    ref winner = search.best_estimator_()
    check_refit(winner, search.best_params_())
    var results = search.cv_results_()
    assert_equal(len(results.params), 40)
    assert_equal(search.n_splits_(), 5)
    for i in range(len(results.params)):
        var time = results.mean_score_time[Item(i)]
        assert_true(isfinite(time) and time >= 0)

    var output = ResultLine("text_randomized")
    emit_cv(output, results, search.n_splits_())
    output.add("std_scores", results.std_test_score)
    output.integer("best_index", search.best_index_())
    output.scalar("best_score", search.best_score_())
    output.scalar("test_score", search.score(test[0], test[1]))
    output.integer("vocabulary_size", len(winner.transformer.get_feature_names_out()))
    output.add("classes", search.classes_())
    output.add("predictions", search.predict(test[0]))
    output.add("probabilities", search.predict_proba(test[0]))
    output.emit()
