"""Compare OvR with randomized tree search against the pinned sklearn source."""

from collections import defaultdict
from pathlib import Path
import subprocess
import sys

import numpy as np
import sklearn
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def main(executable):
    for module in (
        "sklearn/multiclass.py",
        "sklearn/model_selection/_search.py",
        "sklearn/model_selection/_split.py",
        "sklearn/tree/_classes.py",
    ):
        reference = subprocess.check_output(
            ["git", "-C", ROOT.parent / "scikit-learn", "show", f"{REVISION}:{module}"]
        )
        assert (Path(sklearn.__file__).parent.parent / module).read_bytes() == reference

    actual = defaultdict(list)
    for line in subprocess.check_output([executable], text=True).splitlines():
        name, *values = line.split()
        actual[name].append([float(value) for value in values])

    rows = np.arange(45)
    classes = rows % 3
    X = np.column_stack((
        classes * 1.5 + (rows * 7 % 5) / 3,
        (rows * 5 % 11) / 4 - classes,
    )).astype(np.float32)
    y = classes * 2 - 1
    template = RandomizedSearchCV(
        DecisionTreeClassifier(random_state=0), {"max_depth": [1, 2, 3]},
        n_iter=2, random_state=1, cv=StratifiedKFold(3), error_score="raise",
    )
    model = OneVsRestClassifier(template).fit(X, y)
    np.testing.assert_array_equal(actual.pop("class"), model.classes_[:, None])
    np.testing.assert_array_equal(actual.pop("prediction"), model.predict(X)[:, None])
    np.testing.assert_array_equal(
        actual.pop("best_depth"),
        [[search.best_params_["max_depth"]] for search in model.estimators_],
    )

    candidates = []
    fold_scores = []
    for search in model.estimators_:
        results = search.cv_results_
        candidates.extend(zip(
            (params["max_depth"] for params in results["params"]),
            results["mean_test_score"],
            results["rank_test_score"],
            strict=True,
        ))
        fold_scores.extend(np.column_stack([
            results[f"split{fold}_test_score"] for fold in range(search.n_splits_)
        ]).ravel())
    got = np.asarray(actual.pop("candidate"))
    expected = np.asarray(candidates)
    np.testing.assert_array_equal(got[:, [0, 2]], expected[:, [0, 2]])
    np.testing.assert_allclose(
        np.ravel(actual.pop("fold_score")), fold_scores, rtol=0, atol=1e-15
    )
    # The score means and normalized probabilities can differ in their last bits.
    np.testing.assert_allclose(got[:, 1], expected[:, 1], rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        actual.pop("probability"), model.predict_proba(X), rtol=0, atol=1e-15
    )
    assert not actual
    print(f"PASS OvR randomized tree search against sklearn {REVISION}")


if __name__ == "__main__":
    main(sys.argv[1])
