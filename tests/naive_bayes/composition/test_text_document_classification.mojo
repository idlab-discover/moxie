# SPDX-License-Identifier: BSD-3-Clause
"""Run the ComplementNB row of the 20 Newsgroups document classification gallery."""

from std.sys import argv

from moxie.feature_extraction.text import TfidfVectorizer
from moxie.naive_bayes import ComplementNB, NumericDomain
from moxie.pipeline import make_pipeline
from numojo import NDArray
from parity_io import ResultLine
from text_corpus import Labels, load_documents


def main() raises:
    var args = argv()
    if len(args) != 3:
        raise Error("Usage: text-document-classification TRAIN.tsv TEST.tsv")
    var train = load_documents(String(args[1]))
    var test = load_documents(String(args[2]))
    var model = make_pipeline(
        TfidfVectorizer(
            sublinear_tf=True, max_df=Float64(0.5), min_df=5, stop_words=String("english"),
        ),
        ComplementNB[NumericDomain[DType.int64]](alpha=0.1),
    )
    _ = model.fit(train[0], train[1])
    var classes: Labels = model.get_classes()
    var predictions: Labels = model.predict(test[0])
    var probabilities: NDArray[DType.float64] = model.predict_proba(test[0])
    print("vocabulary", "\t".join(model.transformer.get_feature_names_out()), sep="\t")
    var output = ResultLine("complement_nb")
    output.add("classes", classes)
    output.add("predictions", predictions)
    output.add("probabilities", probabilities)
    output.scalar("accuracy", model.score(test[0], test[1]))
    output.emit()
