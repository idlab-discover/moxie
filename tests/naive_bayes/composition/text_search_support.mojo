# SPDX-License-Identifier: BSD-3-Clause
"""Shared raw-document Pipeline search adapter and parity result formatting."""

from std.testing import assert_equal
from std.utils import Variant

from numojo import Item, NDArray, Shape
from moxie.feature_extraction.text import TfidfVectorizer
from moxie.model_selection import (
    EstimatorScore, IndexArray, IndexSplit, SearchAdapter, SearchResults,
    StratifiedKFold, select_rows,
)
from moxie.naive_bayes import ComplementNB, NumericDomain
from moxie.pipeline import Pipeline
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

    var folds: Int

    def __init__(out self, folds: Int = 3):
        self.folds = folds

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
        var cursor = StratifiedKFold(self.folds).split(self.n_samples(X, y), y.copy())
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


def emit_cv(
    mut output: ResultLine, results: SearchResults[Candidate], folds: Int,
) raises:
    var candidate_values = NDArray[DType.float64](Shape(len(results.params), 5))
    var scores = NDArray[DType.float64](Shape(len(results.params), folds))
    for i in range(len(results.params)):
        ref candidate = results.params[i]
        candidate_values[Item(i, 0)] = candidate["complementnb__alpha"][Float64]
        candidate_values[Item(i, 1)] = candidate["tfidfvectorizer__max_df"][Float64]
        candidate_values[Item(i, 2)] = Float64(candidate["tfidfvectorizer__min_df"][Int])
        candidate_values[Item(i, 3)] = Float64(candidate["tfidfvectorizer__ngram_range"][NgramRange][1])
        candidate_values[Item(i, 4)] = 1.0 if candidate["tfidfvectorizer__norm"][String] == "l1" else 2.0
        for fold in range(folds):
            scores[Item(i, fold)] = results.scores.test_scores[Item(i, fold, 0)]
    output.add("candidates", candidate_values)
    output.add("split_scores", scores)
    output.add("means", results.mean_test_score)
    output.add("ranks", results.rank_test_score)


def check_refit(winner: Model, best: Dict[String, Candidate]) raises:
    var fitted_params = winner.get_params()
    assert_equal(fitted_params.estimator.alpha, best["complementnb__alpha"][Float64])
    assert_equal(fitted_params.transformer.count.max_df[Float64], best["tfidfvectorizer__max_df"][Float64])
    assert_equal(fitted_params.transformer.count.min_df[Int], best["tfidfvectorizer__min_df"][Int])
    assert_equal(fitted_params.transformer.count.ngram_range, best["tfidfvectorizer__ngram_range"][NgramRange])
    assert_equal(fitted_params.transformer.weighting.norm.value(), best["tfidfvectorizer__norm"][String])
