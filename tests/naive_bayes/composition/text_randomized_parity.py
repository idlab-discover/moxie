# SPDX-License-Identifier: BSD-3-Clause
"""Load the gallery dataset and compare the native randomized search with sklearn."""

import argparse
from pathlib import Path
import subprocess

import numpy as np

from text_grid_parity import SEARCH, SPLIT, candidate_values, io, nb, pipeline, search, split, text


def load_data():
    source = "sklearn/datasets/_twenty_newsgroups.py"
    io.verify_reference([source])
    dataset = io.load_pinned(source, name="sklearn.datasets._moxie_pinned_newsgroups")
    io.pinned_code(dataset.fetch_20newsgroups, source)
    return dataset.fetch_20newsgroups


def prepare_split(fetch, data_home, subset):
    data = fetch(
        data_home=data_home,
        subset=subset,
        categories=["alt.atheism", "talk.religion.misc"],
        shuffle=True,
        random_state=42,
        remove=("headers", "footers", "quotes"),
    )
    assert data.target_names == ["alt.atheism", "talk.religion.misc"]
    assert len(data.data) == {"train": 857, "test": 570}[subset]
    path = data_home / f"{subset}.tsv"
    # These separators all delimit words under the default token pattern.
    separators = str.maketrans("\t\r\n", "   ")
    with path.open("w", encoding="utf-8") as output:
        for label, document in zip(data.target, data.data, strict=True):
            output.write(f"{label}\t{document.translate(separators)}\n")
    return data, path


def reference_results(train, test):
    io.pinned_code(search.RandomizedSearchCV._run_search, SEARCH)
    io.pinned_code(search.ParameterSampler.__iter__, SEARCH)
    io.pinned_code(split.StratifiedKFold.split, SPLIT)
    model = pipeline.make_pipeline(text.TfidfVectorizer(), nb.ComplementNB())
    grid = {
        "tfidfvectorizer__max_df": (0.2, 0.4, 0.6, 0.8, 1.0),
        "tfidfvectorizer__min_df": (1, 3, 5, 10),
        "tfidfvectorizer__ngram_range": ((1, 1), (1, 2)),
        "tfidfvectorizer__norm": ("l1", "l2"),
        "complementnb__alpha": np.logspace(-6, 6, 13),
    }
    reference = search.RandomizedSearchCV(
        model, grid, n_iter=40, random_state=0, cv=split.StratifiedKFold(5),
        n_jobs=1, error_score="raise",
    ).fit(train.data, train.target)
    results = reference.cv_results_
    assert len(results["params"]) == 40
    return {
        "candidates": candidate_values(results["params"]),
        "split_scores": np.column_stack([results[f"split{i}_test_score"] for i in range(5)]),
        "means": results["mean_test_score"][:, None],
        "std_scores": results["std_test_score"][:, None],
        "ranks": results["rank_test_score"][:, None],
        "best_index": reference.best_index_,
        "best_score": reference.best_score_,
        "test_score": reference.score(test.data, test.target),
        "vocabulary_size": len(reference.best_estimator_.named_steps.tfidfvectorizer.vocabulary_),
        "classes": reference.classes_,
        "predictions": reference.predict(test.data),
        "probabilities": reference.predict_proba(test.data),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("data_home", type=Path)
    args = parser.parse_args()
    args.data_home.mkdir(parents=True, exist_ok=True)
    fetch = load_data()
    train, train_path = prepare_split(fetch, args.data_home, "train")
    test, test_path = prepare_split(fetch, args.data_home, "test")
    expected = reference_results(train, test)
    native = io.parse_results(
        subprocess.check_output([args.runner, train_path, test_path], text=True)
    )["text_randomized"]
    assert native.keys() == expected.keys()
    for name, value in expected.items():
        # The native grid uses decimal alpha literals. NumPy evaluates logspace.
        rtol = 1e-15 if name == "candidates" else 0
        atol = {"means": 2e-16, "std_scores": 2e-16,
                "best_score": 2e-16, "probabilities": 1e-11}.get(name, 0)
        error = io.close(native[name], value, rtol, atol, name)
        if name == "probabilities":
            print(f"PASS 40 candidates × 5 folds, 857 train / 570 test documents, "
                  f"winner {native['best_index']:.0f}, CV accuracy {native['best_score']:.6f}, "
                  f"test accuracy {native['test_score']:.6f}, probability error {error:.3g}")


if __name__ == "__main__":
    main()
