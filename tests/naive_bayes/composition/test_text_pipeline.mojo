# SPDX-License-Identifier: BSD-3-Clause
"""Dense text features compose with the native Naive Bayes classifiers."""
from std.testing import assert_equal, assert_false, assert_raises
from numojo import NDArray, Shape, Item

from moxie.base import clone
from moxie.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from moxie.naive_bayes import ComplementNB, MultinomialNB, NumericDomain
from moxie.pipeline import make_pipeline
from parity_io import ResultLine

comptime Labels = NDArray[DType.int64]
comptime Domain = NumericDomain[DType.int64]


def main() raises:
    var train: List[String] = [
        "Green tea tea mint", "Roasted coffee bean", "green tea leaf",
        "coffee bean roast", "ginger tea leaf", "black coffee roast",
    ]
    var query: List[String] = ["green tea", "coffee coffee", "unseen", "tea coffee"]
    var labels = Labels(Shape(len(train)))
    for i in range(len(train)):
        labels[Item(i)] = 9 if i % 2 == 0 else -3
    var weights: List[Float64] = [1.0, 2.0, 1.0, 1.0, 3.0, 1.0]

    var counts = make_pipeline(CountVectorizer(), MultinomialNB[Domain, DType.int64]())
    with assert_raises(contains="NotFittedError"):
        _ = counts.predict_proba(query)
    _ = counts.fit(train, labels, sample_weight=weights)
    var multinomial = ResultLine("multinomial_counts")
    multinomial.add("classes", counts.get_classes())
    multinomial.add("predictions", counts.predict(query))
    multinomial.add("probabilities", counts.predict_proba(query))
    multinomial.add("feature_count", counts.estimator.feature_count_)
    multinomial.emit()

    var separate = make_pipeline(
        CountVectorizer(), TfidfTransformer[DType.int64](), ComplementNB[Domain](),
    )
    _ = separate.estimator.estimator.set_fit_request(sample_weight="training")
    _ = separate.fit(train, labels, metadata={"training": weights.copy()})
    var complement = ResultLine("complement_tfidf")
    complement.add("classes", separate.get_classes())
    complement.add("predictions", separate.predict(query))
    complement.add("probabilities", separate.predict_proba(query))
    complement.add("log_probabilities", separate.predict_log_proba(query))
    complement.add("feature_count", separate.estimator.estimator.feature_count_)
    complement.emit()

    var combined = make_pipeline(TfidfVectorizer(), ComplementNB[Domain]())
    _ = combined.fit(train, labels, sample_weight=weights)
    assert_equal(combined.predict_proba(query).tolist(), separate.predict_proba(query).tolist())

    var fresh = clone(separate)
    assert_false(fresh.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict(query)
    _ = fresh.fit(train, labels, metadata={"training": weights.copy()})
    assert_equal(fresh.predict(query).tolist(), separate.predict(query).tolist())
    assert_equal(fresh.predict_proba(query).tolist(), separate.predict_proba(query).tolist())
    var changed: List[String] = ["token one", "token two"]
    var changed_labels = Labels(Shape(2))
    changed_labels[Item(0)] = -8
    changed_labels[Item(1)] = 4
    _ = fresh.fit(changed, changed_labels)
    assert_equal(fresh.get_classes().tolist(), [-8, 4])
    assert_equal(fresh.transformer.get_feature_names_out(), ["one", "token", "two"])
    assert_equal(separate.get_classes().tolist(), [-3, 9])
