# SPDX-License-Identifier: BSD-3-Clause
"""Search a dense text Pipeline on raw documents with native cross-validation."""

from std.testing import assert_equal, assert_false, assert_raises
from std.utils import Variant

from numojo import Item, NDArray, Shape, array
from moxie.base import clone
from moxie.feature_extraction.text import TfidfVectorizer
from moxie.model_selection import (
    ErrorPolicy, EstimatorScore, GridSearchCV, IndexArray, IndexSplit,
    SearchAdapter, StratifiedKFold, select_rows,
)
from moxie.naive_bayes import ComplementNB, NumericDomain
from moxie.pipeline import Pipeline, make_pipeline
from parity_io import ResultLine

comptime Documents = List[String]
comptime Labels = NDArray[DType.int64]
comptime Vectorizer = TfidfVectorizer[]
comptime Classifier = ComplementNB[NumericDomain[DType.int64]]
comptime Model = Pipeline[Vectorizer, Classifier]
comptime NgramRange = Tuple[Int, Int]
comptime Candidate = Variant[Float64, Int, String, NgramRange]
comptime Weight = List[Float64]
comptime Metadata = Optional[Weight]


struct TextSearchAdapter(SearchAdapter):
    comptime Value = Candidate
    comptime Scorer = EstimatorScore[Model, Documents, Labels, Weight]

    def __init__(out self):
        pass

    def n_samples(self, X: Documents, y: Labels) raises -> Int:
        if y.ndim != 1 or y.shape[0] != len(X):
            raise Error("ValueError: expected one label per document")
        return len(X)

    def input_rows(self, X: Documents, rows: IndexArray, train: IndexArray) raises -> Documents:
        return select_rows(X, rows)

    def target_rows(self, y: Labels, rows: IndexArray) raises -> Labels:
        return select_rows(y, rows)

    def validate_metadata(self, metadata: Metadata, n_samples: Int) raises:
        if metadata and len(metadata.value()) != n_samples:
            raise Error("ValueError: expected one weight per document")

    def metadata_rows(self, metadata: Metadata, rows: IndexArray) raises -> Metadata:
        if metadata:
            return select_rows(metadata.value(), rows)
        return None

    def fit(self, mut model: Model, X: Documents, y: Labels, metadata: Metadata) raises:
        if metadata:
            _ = model.fit(X, y, sample_weight=metadata.value())
        else:
            _ = model.fit(X, y)

    def default_scorer(self) -> Self.Scorer:
        return Self.Scorer()

    def default_cv(self, X: Documents, y: Labels) raises -> List[IndexSplit]:
        var cursor = StratifiedKFold(3).split(self.n_samples(X, y), y.copy())
        var splits = List[IndexSplit]()
        while True:
            var split = cursor.next()
            if not split:
                break
            splits.append(split.value().copy())
        return splits^

    def configure(self, mut model: Model, candidate: Dict[String, Self.Value]) raises:
        var params = model.get_params()
        for entry in candidate.items():
            ref value = entry.value
            if entry.key == "complementnb__alpha":
                params.estimator.alpha = value[Float64]
            elif entry.key == "tfidfvectorizer__max_df":
                params.transformer.count.max_df = value[Float64]
            elif entry.key == "tfidfvectorizer__min_df":
                params.transformer.count.min_df = value[Int]
            elif entry.key == "tfidfvectorizer__ngram_range":
                params.transformer.count.ngram_range = value[NgramRange]
            elif entry.key == "tfidfvectorizer__norm":
                params.transformer.weighting.norm = value[String].copy()
            else:
                raise Error("Unknown text search parameter: " + entry.key)
        _ = model.set_params(params)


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
    var candidate_values = NDArray[DType.float64](Shape(len(results.params), 5))
    var scores = NDArray[DType.float64](Shape(len(results.params), search.n_splits_()))
    for i in range(len(results.params)):
        ref candidate = results.params[i]
        candidate_values[Item(i, 0)] = candidate["complementnb__alpha"][Float64]
        candidate_values[Item(i, 1)] = candidate["tfidfvectorizer__max_df"][Float64]
        candidate_values[Item(i, 2)] = Float64(candidate["tfidfvectorizer__min_df"][Int])
        candidate_values[Item(i, 3)] = Float64(candidate["tfidfvectorizer__ngram_range"][NgramRange][1])
        candidate_values[Item(i, 4)] = 1.0 if candidate["tfidfvectorizer__norm"][String] == "l1" else 2.0
        for fold in range(search.n_splits_()):
            scores[Item(i, fold)] = results.scores.test_scores[Item(i, fold, 0)]

    var best = search.best_params_()
    ref winner = search.best_estimator_()
    var fitted_params = winner.get_params()
    assert_equal(fitted_params.estimator.alpha, best["complementnb__alpha"][Float64])
    assert_equal(fitted_params.transformer.count.max_df[Float64], best["tfidfvectorizer__max_df"][Float64])
    assert_equal(fitted_params.transformer.count.min_df[Int], best["tfidfvectorizer__min_df"][Int])
    assert_equal(fitted_params.transformer.count.ngram_range, best["tfidfvectorizer__ngram_range"][NgramRange])
    assert_equal(fitted_params.transformer.weighting.norm.value(), best["tfidfvectorizer__norm"][String])

    var output = ResultLine(name)
    output.add("candidates", candidate_values)
    output.add("split_scores", scores)
    output.add("means", results.mean_test_score)
    output.add("ranks", results.rank_test_score)
    output.integer("best_index", search.best_index_())
    output.scalar("best_score", search.best_score_())
    output.integer("vocabulary_size", len(winner.transformer.get_feature_names_out()))
    output.add("classes", search.classes_())
    output.add("predictions", search.predict(query))
    output.add("probabilities", search.predict_proba(query))
    output.emit()
