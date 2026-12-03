"""Compare the native dense KMeans search and CV composition with pinned sklearn."""

from collections import defaultdict
from inspect import getfile, unwrap
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score

from tools.compose_parity_io import REFERENCE, REVISION, verify_reference


def check_oracle():
    sources = {
        KMeans: "sklearn/cluster/_kmeans.py",
        GridSearchCV: "sklearn/model_selection/_search.py",
        KFold: "sklearn/model_selection/_split.py",
        cross_val_score: "sklearn/model_selection/_validation.py",
    }
    verify_reference(list(sources.values()))
    for obj, relative in sources.items():
        assert Path(getfile(unwrap(obj))).read_bytes() == (REFERENCE / relative).read_bytes(), relative


def check_dtype(name, records):
    rows = np.arange(19)
    X = np.column_stack(
        (8 * (rows % 3) + (rows % 7) * 0.25, 3 * (rows % 3) + (rows % 5) * 0.125)
    ).astype(name)
    model = KMeans(n_clusters=3, n_init=1, random_state=0)
    search = GridSearchCV(model, {"n_clusters": [2, 3, 4]}, error_score="raise").fit(X)
    results = search.cv_results_
    assert set(records) == {"winner", "candidate", "fold", "prediction", "refit", "cv5", "cv3"}

    def exact(actual, expected):
        np.testing.assert_array_equal(actual, expected, strict=True)

    def scores(actual, expected):
        # Allow Float32 inertia rounding and Float64 reduction-order differences.
        rtol, atol = (2e-6, 2e-7) if name == "float32" else (1e-12, 1e-12)
        assert np.shape(actual) == np.shape(expected)
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)

    index, count, score = records["winner"][0]
    assert len(records["winner"]) == 1
    assert int(index) == search.best_index_
    assert int(count) == search.best_params_["n_clusters"]
    scores(float(score), search.best_score_)

    counts, means, stds, ranks = zip(*records["candidate"], strict=True)
    exact(np.array(counts, dtype=np.int64), np.array([p["n_clusters"] for p in results["params"]]))
    exact(np.array(ranks, dtype=results["rank_test_score"].dtype), results["rank_test_score"])
    scores(np.array(means, dtype=float), results["mean_test_score"])
    scores(np.array(stds, dtype=float), results["std_test_score"])

    fold_indices = np.array([record[:2] for record in records["fold"]], dtype=np.int64)
    exact(fold_indices, np.array([(i, j) for i in range(3) for j in range(5)]))
    actual_folds = np.array([record[2] for record in records["fold"]], dtype=float).reshape(3, 5)
    expected_folds = np.column_stack([results[f"split{j}_test_score"] for j in range(5)])
    scores(actual_folds, expected_folds)
    scores(np.array(records["cv5"], dtype=float)[:, 0], cross_val_score(model, X))
    scores(np.array(records["cv3"], dtype=float)[:, 0], cross_val_score(model, X, cv=3))

    expected_labels = search.predict(X)
    # Moxie cluster labels use Int64. Compare label values in a common dtype.
    exact(np.array(records["prediction"], dtype=np.int64)[:, 0], expected_labels.astype(np.int64))
    scores(
        np.array(records["refit"], dtype=float),
        [[search.score(X), search.best_estimator_.inertia_]],
    )
    print(f"{name} PASS: 15 grid fold scores, 8 standalone CV scores, ranks, winner and refit")


def main(driver):
    check_oracle()
    print(f"scikit-learn oracle {REVISION}")
    output = subprocess.check_output([str(Path(driver).resolve())], text=True)
    by_dtype = defaultdict(lambda: defaultdict(list))
    for line in output.splitlines():
        dtype, kind, *values = line.split()
        by_dtype[dtype][kind].append(values)
    assert set(by_dtype) == {"float32", "float64"}
    for name, records in by_dtype.items():
        check_dtype(name, records)


if __name__ == "__main__":
    main(sys.argv[1])
