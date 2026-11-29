"""Compare Boolean dense scoring, prediction and search to pinned sklearn."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
import sklearn
from sklearn import config_context
from sklearn.dummy import DummyClassifier
from sklearn.metrics import get_scorer
from sklearn.model_selection import GridSearchCV, check_cv, cross_val_predict, cross_val_score
from sklearn.svm import SVC

from parity import REVISION, ROOT, compare, native_output, verify_oracle


def expected():
    X = np.array([2.2, -3.1, 1.23, 0.31, -2.4, -1.28, 3.3, 1.08, -2.2, 2.4, -1.18, -0.23], dtype=float)[:, None]
    y = np.array([True, False, True, True, False, False, True, False, False, True, False, False])
    weights = np.array([2, 1, 3, 1, 2, 3, 4, 2, 1, 5, 2, 1], dtype=float)
    vector = ~y
    column = vector[::-1, None]
    matrix = np.column_stack([vector, np.arange(len(y)) < 8])
    model = DummyClassifier(strategy="most_frequent")
    svc = SVC(kernel="linear", tol=1e-8)
    result = {}
    for name, target in (
        ("vector", vector), ("column", column), ("list", y.tolist()), ("multilabel", matrix),
    ):
        splitter = check_cv(3, y=target, classifier=True)
        for i, (_, test) in enumerate(splitter.split(X, target)):
            result[f"{name}_split_{i}"] = test

    result["vector_f1"] = cross_val_score(model, X, vector, scoring="f1", cv=3, error_score="raise")
    result["multilabel_f1"] = cross_val_score(
        model, X, matrix, scoring="f1_micro", cv=3, error_score="raise",
    )
    result["multilabel_predict"] = cross_val_predict(model, X, matrix, cv=3).ravel()
    with config_context(enable_metadata_routing=True):
        result["column_weighted_f1"] = cross_val_score(
            model.set_fit_request(sample_weight=False), X, column,
            scoring=get_scorer("f1").set_score_request(sample_weight=True), cv=3,
            params={"sample_weight": weights}, error_score="raise",
        )
        result["list_auc"] = cross_val_score(
            svc.set_fit_request(sample_weight=True), X, y.tolist(),
            scoring=get_scorer("roc_auc").set_score_request(sample_weight=True), cv=3,
            params={"sample_weight": weights}, error_score="raise",
        )
    result["list_predict"] = cross_val_predict(svc, X, y.tolist(), cv=3)
    search = GridSearchCV(svc, {"C": [0.02, 1.0, 10.0]}, scoring="f1", cv=3, error_score="raise")
    search.fit(X, y.tolist())
    result["search_best_index"] = [search.best_index_]
    result["search_best_score"] = [search.best_score_]
    result["search_mean_score"] = search.cv_results_["mean_test_score"]
    result["search_predict"] = search.predict(X)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    verify_oracle(scoring=True, ranking=True)
    for path in ("dummy.py", "model_selection/_search.py", "svm/_base.py", "svm/_classes.py"):
        committed = subprocess.check_output(
            ["git", "-C", ROOT.parent / "scikit-learn", "show", f"{REVISION}:sklearn/{path}"]
        )
        if (Path(sklearn.__file__).resolve().parent / path).read_bytes() != committed:
            raise RuntimeError(f"Oracle {path} differs from local sklearn {REVISION}")
    actual = native_output(args.executable, expected_warnings=[])
    reference = expected()
    exact = [key for key in reference if "_split_" in key or "predict" in key or key == "search_best_index"]
    for key in exact:
        np.testing.assert_array_equal(actual[key], reference[key], err_msg=key)
    compare(actual, reference)
    print(
        f"Matched {sum(len(reference[key]) for key in exact)} exact indices and predictions, "
        f"and {sum(len(values) for key, values in reference.items() if key not in exact)} scores "
        f"against sklearn {REVISION}. Native shape, ownership, and error assertions passed."
    )


if __name__ == "__main__":
    main()
