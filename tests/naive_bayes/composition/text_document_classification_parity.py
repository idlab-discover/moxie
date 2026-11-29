# SPDX-License-Identifier: BSD-3-Clause
"""Compare the dense ComplementNB pipeline with the pinned 20 Newsgroups gallery."""

import argparse
from pathlib import Path
import subprocess

import numpy as np

from text_corpus import io, load_data, write_documents

GALLERY = "examples/text/plot_document_classification_20newsgroups.py"
NB = "sklearn/naive_bayes.py"
TEXT = "sklearn/feature_extraction/text.py"
PIPELINE = "sklearn/pipeline.py"
CATEGORIES = ["alt.atheism", "comp.graphics", "sci.space", "talk.religion.misc"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("data_home", type=Path)
    args = parser.parse_args()
    args.data_home.mkdir(parents=True, exist_ok=True)
    io.verify_reference([GALLERY, NB, TEXT, PIPELINE])
    nb, text, pipeline = map(io.load_pinned, (NB, TEXT, PIPELINE))
    io.pinned_code(nb.ComplementNB.fit, NB)
    io.pinned_code(text.TfidfVectorizer.fit_transform, TEXT)
    io.pinned_code(pipeline.Pipeline.fit, PIPELINE)
    fetch = load_data()
    train, test = (
        fetch(
            data_home=args.data_home, subset=subset, categories=CATEGORIES,
            shuffle=True, random_state=42, remove=("headers", "footers", "quotes"),
        )
        for subset in ("train", "test")
    )
    assert train.target_names == test.target_names == CATEGORIES
    assert (len(train.data), len(test.data)) == (2034, 1353)

    # Use the gallery preprocessing and its ComplementNB configuration.
    reference = pipeline.make_pipeline(
        text.TfidfVectorizer(sublinear_tf=True, max_df=0.5, min_df=5, stop_words="english"),
        nb.ComplementNB(alpha=0.1),
    ).fit(train.data, train.target)
    train_path = args.data_home / "document-classification-train.tsv"
    test_path = args.data_home / "document-classification-test.tsv"
    write_documents(train_path, train)
    write_documents(test_path, test)
    output = subprocess.check_output([args.runner, train_path, test_path], text=True)
    vocabulary = [line.split("\t")[1:] for line in output.splitlines()
                  if line.startswith("vocabulary\t")]
    expected_vocabulary = reference.named_steps.tfidfvectorizer.get_feature_names_out()
    assert len(vocabulary) == 1
    np.testing.assert_array_equal(vocabulary[0], expected_vocabulary)

    native = io.parse_results(output)["complement_nb"]
    assert set(native) == {"classes", "predictions", "probabilities", "accuracy"}
    io.close(native["classes"], reference.classes_, 0, 0, "class order")
    io.close(native["predictions"], reference.predict(test.data), 0, 0, "predictions")
    io.close(native["accuracy"], reference.score(test.data, test.target), 0, 0, "accuracy")
    error = io.close(native["probabilities"], reference.predict_proba(test.data),
                     0, 1e-11, "probabilities")
    print(f"PASS {len(train.data)} train / {len(test.data)} test documents, "
          f"{len(expected_vocabulary)} vocabulary terms, "
          f"accuracy {native['accuracy']:.6f}, maximum probability error {error:.3g}")


if __name__ == "__main__":
    main()
