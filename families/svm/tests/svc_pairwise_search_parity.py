"""Compare weighted precomputed SVC model selection against pinned sklearn."""

from collections import defaultdict
from pathlib import Path
import subprocess

import numpy as np
from sklearn import config_context, svm
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.model_selection import _search, _validation
from sklearn.utils import metaestimators


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parents[2] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def main():
    assert subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True,
    ).strip() == REVISION
    for module in (svm._base, svm._classes, _search, _validation, metaestimators):
        source = Path(*module.__name__.split(".")).with_suffix(".py")
        expected = subprocess.check_output(["git", "-C", REFERENCE, "show", f"{REVISION}:{source}"])
        assert Path(module.__file__).read_bytes() == expected, module.__file__

    rows = np.arange(12)
    labels = rows % 2
    X = np.column_stack((rows % 5 - 2 + labels, rows % 3 - labels)).astype(np.float64)
    y = 2 * labels - 1
    gram = X @ X.T
    folds = []
    for fold in range(3):
        test = rows[4 * fold : 4 * (fold + 1)]
        train = rows[rows // 4 != fold][::-1]
        folds.append((train, test))
    fit_weights = (1 + rows % 3).astype(np.float64)
    score_weights = (1 + rows % 5).astype(np.float64)

    with config_context(enable_metadata_routing=True):
        model = svm.SVC(kernel="precomputed", tol=1e-9)
        model.set_fit_request(sample_weight="fit_weights")
        model.set_score_request(sample_weight="score_weights")
        cv = cross_val_score(
            model, gram, y, cv=folds, error_score="raise",
            params={"fit_weights": fit_weights, "score_weights": score_weights},
        )
        search = GridSearchCV(
            model, {"C": [0.05, 0.5, 2.0]}, cv=folds,
            error_score="raise", return_train_score=True,
        ).fit(gram, y, fit_weights=fit_weights, score_weights=score_weights)

    actual = defaultdict(list)
    output = subprocess.check_output([ROOT / "builds/test_svc_pairwise_search"], text=True)
    for line in output.splitlines():
        key, value = line.split()
        actual[key].append(float(value))
    np.testing.assert_allclose(actual["cv"], cv, rtol=0, atol=1e-15)
    for subset in ("train", "test"):
        scores = np.column_stack([search.cv_results_[f"split{i}_{subset}_score"] for i in range(3)])
        np.testing.assert_allclose(actual[subset], scores.ravel(), rtol=0, atol=1e-15)
    np.testing.assert_array_equal(actual["rank"], search.cv_results_["rank_test_score"])
    np.testing.assert_array_equal(actual["best"], [search.best_params_["C"]])
    query = gram[[1, 4, 7, 10]]
    np.testing.assert_array_equal(actual["predict"], search.predict(query))
    # Float64 reduction order and solver stopping can move the margins slightly.
    np.testing.assert_allclose(actual["decision"], search.decision_function(query), rtol=2e-6, atol=2e-7)
    print("PASS precomputed SVC cross-validation, grid search, and refit (33 comparisons)")


if __name__ == "__main__":
    main()
