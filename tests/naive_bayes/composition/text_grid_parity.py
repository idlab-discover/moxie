# SPDX-License-Identifier: BSD-3-Clause
"""Compare the dense text grid with pinned scikit-learn search and refit."""

from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import compose_parity_io as io

NB = "sklearn/naive_bayes.py"
TEXT = "sklearn/feature_extraction/text.py"
PIPELINE = "sklearn/pipeline.py"
SPLIT = "sklearn/model_selection/_split.py"
SEARCH = "sklearn/model_selection/_search.py"
VALIDATION = "sklearn/model_selection/_validation.py"
io.verify_reference([NB, TEXT, PIPELINE, SPLIT, SEARCH, VALIDATION])
nb, text, pipeline, split, search, validation = map(
    io.load_pinned, (NB, TEXT, PIPELINE, SPLIT, SEARCH, VALIDATION),
)
search.check_cv = split.check_cv
for name in (
    "_fit_and_score", "_aggregate_score_dicts", "_insert_error_scores",
    "_normalize_score_results", "_warn_or_raise_about_fit_failures",
):
    setattr(search, name, getattr(validation, name))

for method, source in (
    (nb.ComplementNB.fit, NB),
    (text.TfidfVectorizer.fit_transform, TEXT),
    (pipeline.Pipeline.fit, PIPELINE),
    (split.StratifiedKFold.split, SPLIT),
    (search.GridSearchCV.fit, SEARCH),
    (search._fit_and_score, VALIDATION),
):
    io.pinned_code(method, source)

documents = [
    "common green tea mint", "common roasted coffee bean",
    "common green tea leaf", "common dark coffee roast",
    "common leaf green tea", "common bean dark coffee",
    "common green tea roasted coffee", "common dark coffee green tea",
    "common ginger green tea", "common dark coffee cocoa",
    "common green tea garden", "common dark coffee kitchen",
]
labels = np.array([9, -3] * 6, dtype=np.int64)
query = ["green tea", "dark coffee", "unseen", "tea coffee"]
grid = {
    "complementnb__alpha": [0.01, 2.0],
    "tfidfvectorizer__max_df": [0.75, 1.0],
    "tfidfvectorizer__min_df": [1, 2],
    "tfidfvectorizer__ngram_range": [(1, 1), (1, 2)],
    "tfidfvectorizer__norm": ["l1", "l2"],
}


def candidate_values(candidates):
    return [
        [candidate["complementnb__alpha"], candidate["tfidfvectorizer__max_df"],
         candidate["tfidfvectorizer__min_df"], candidate["tfidfvectorizer__ngram_range"][1],
         {"l1": 1, "l2": 2}[candidate["tfidfvectorizer__norm"]]]
        for candidate in candidates
    ]


def reference_results(fit_params):
    model = pipeline.make_pipeline(text.TfidfVectorizer(), nb.ComplementNB())
    reference = search.GridSearchCV(model, grid, cv=3, error_score="raise")
    reference.fit(documents, labels, **fit_params)
    results = reference.cv_results_
    if not fit_params:
        assert np.unique(results["rank_test_score"]).size > 1
    expected_split_scores = np.column_stack([results[f"split{i}_test_score"] for i in range(3)])
    winner = reference.best_estimator_
    return {
        "candidates": candidate_values(results["params"]),
        "split_scores": expected_split_scores,
        "means": results["mean_test_score"][:, None],
        "ranks": results["rank_test_score"][:, None],
        "best_index": reference.best_index_,
        "best_score": reference.best_score_,
        "vocabulary_size": len(winner.named_steps.tfidfvectorizer.vocabulary_),
        "classes": reference.classes_,
        "predictions": reference.predict(query),
        "probabilities": reference.predict_proba(query),
    }


if __name__ == "__main__":
    native = io.parse_results(subprocess.check_output([sys.argv[1]], text=True))
    fit_weights = [1.0, 2.0, 1.0, 3.0, 2.0, 1.0, 4.0, 1.0, 1.0, 2.0, 1.0, 1.0]
    cases = {"text_grid": {}, "weighted_text_grid": {"complementnb__sample_weight": fit_weights}}
    assert native.keys() == cases.keys()
    for case, fit_params in cases.items():
        expected = reference_results(fit_params)
        actual = native[case]
        assert actual.keys() == expected.keys()
        for name, value in expected.items():
            tolerance = 1e-13 if name == "probabilities" else 0
            error = io.close(actual[name], value, 0, tolerance, f"{case} {name}")
            if name == "probabilities":
                print(f"PASS {case}, {len(expected['candidates'])} candidates × 3 folds, "
                      f"exact grid and refit results with maximum probability error {error:.3g}")
