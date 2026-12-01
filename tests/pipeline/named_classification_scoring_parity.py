"""Compare native named scorers, Pipeline CV and search with pinned sklearn."""
from filecmp import cmp
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import get_scorer
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, check_cv, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
ORACLE = ROOT.parent / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"
SOURCES = (
    "sklearn/metrics/_classification.py",
    "sklearn/metrics/_scorer.py",
    "sklearn/model_selection/_search.py",
    "sklearn/model_selection/_split.py",
    "sklearn/model_selection/_validation.py",
    "sklearn/pipeline.py",
)
NAMES = ("accuracy", "precision_macro", "recall_macro", "f1_macro")


def output(binary):
    return subprocess.check_output([binary], text=True).splitlines()


def search_values(prefix, search, refit_score, names, n_splits):
    results = search.cv_results_
    values = {
        f"{prefix}_C": results["param_svc__C"].astype(float),
        f"{prefix}_best": [search.best_index_],
        f"{prefix}_score": [refit_score],
    }
    for name in names:
        values[f"{prefix}_{name}_mean"] = results[f"mean_test_{name}"]
        values[f"{prefix}_{name}_rank"] = results[f"rank_test_{name}"]
        for partition in ("train", "test"):
            values[f"{prefix}_{name}_{partition}"] = np.column_stack(
                [results[f"split{fold}_{partition}_{name}"] for fold in range(n_splits)]
            ).ravel()
    return values


def main():
    assert subprocess.check_output(
        ["git", "-C", ORACLE, "rev-parse", "HEAD"], text=True,
    ).strip() == REVISION
    assert not subprocess.check_output(
        ["git", "-C", ORACLE, "status", "--porcelain", "--", *SOURCES], text=True,
    )
    installed = Path(sklearn.__file__).resolve().parent.parent
    for source in SOURCES:
        assert cmp(installed / source, ORACLE / source, shallow=False), source
    scorers = {name: get_scorer(name) for name in NAMES}

    truth = np.array([0, 1, 2, 0, 2, 1])
    predicted = np.array([1, 1, 0, 0, 0, 1])
    bool_truth = np.array([False, True, False, False, True, True])
    bool_predicted = np.array([True, True, False, False, False, True])
    weights = np.array([1, 8, 3, 1, 2, 4], dtype=np.float32)
    seen = set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        for line in output(sys.argv[1]):
            target, metric, value = line.split()
            y, estimates = truth, predicted
            if target in ("strings", "string_target"):
                labels = np.array(["a", "b", "c"])
                y, estimates = labels[truth], labels[predicted]
            elif target in ("bool_list", "bool_array"):
                y, estimates = bool_truth, bool_predicted
            if target.endswith("_array"):
                y = y.reshape(-1, 1)
            scorer = scorers[metric]
            expected = scorer._score_func(y, estimates, sample_weight=weights, **scorer._kwargs)
            np.testing.assert_allclose(float(value), expected, rtol=0, atol=1e-13, err_msg=line)
            seen.add((target, metric))
    assert len(seen) == 44
    print(f"PASS {len(seen)} weighted classification scorer values against the pinned metrics")

    rows = np.arange(30)
    X = np.column_stack([rows % 3 + rows / 10, (rows * 7) % 5])
    y = rows % 3
    sample_weight = rows % 7 + 1
    model = Pipeline([("scale", StandardScaler()), ("svc", SVC())])
    cv = list(check_cv(None, y, classifier=True).split(X, y))
    precision = scorers["precision_macro"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        weighted = [
            precision(model.fit(X[train], y[train]), X[test], y[test], sample_weight=sample_weight[test])
            for train, test in cv
        ]
        unweighted = [
            precision(model.fit(X[train], y[train]), X[test], y[test])
            for train, test in cv
        ]
        search = GridSearchCV(
            model, {"svc__C": [0.1, 1.0, 10.0]}, scoring=precision, cv=cv,
        ).fit(X, y)
        validation = cross_validate(
            model, X, y, scoring="precision_macro", return_train_score=True, error_score="raise",
        )
        metrics = ["recall_macro", "accuracy", "precision_macro"]
        multi = cross_validate(
            model, X, y, scoring=metrics, return_train_score=True, error_score="raise",
        )
        grid = {"svc__C": [0.1, 1.0, 10.0]}
        search_names = ["recall_macro", "precision_macro"]
        scalar_search = GridSearchCV(
            model, grid, scoring="precision_macro", return_train_score=True,
        ).fit(X, y)
        random_single = RandomizedSearchCV(
            model, grid, scoring="precision_macro", n_iter=2, random_state=7,
            return_train_score=True,
        ).fit(X, y)
        random_multi = RandomizedSearchCV(
            model, grid, scoring=search_names, refit="precision_macro", cv=cv,
            n_iter=2, random_state=7, return_train_score=True,
        ).fit(X, y)
        with sklearn.config_context(enable_metadata_routing=True):
            weighted_model = Pipeline([
                ("scale", StandardScaler().set_fit_request(sample_weight=False)),
                ("svc", SVC().set_fit_request(sample_weight="fit_weights")),
            ])
            weighted_validation = cross_validate(
                weighted_model, X, y,
                scoring=precision.set_score_request(sample_weight="score_weights"),
                cv=cv, params={"fit_weights": rows % 4 + 1, "score_weights": sample_weight},
                return_train_score=True, error_score="raise",
            )
            weighted_multi = cross_validate(
                weighted_model, X, y,
                scoring={
                    name: get_scorer(name).set_score_request(sample_weight="score_weights")
                    for name in metrics
                },
                cv=cv, params={"fit_weights": rows % 4 + 1, "score_weights": sample_weight},
                return_train_score=True, error_score="raise",
            )
            weighted_search = GridSearchCV(
                weighted_model, [grid],
                scoring={
                    name: get_scorer(name).set_score_request(sample_weight=True)
                    for name in search_names
                },
                refit="precision_macro", cv=cv, return_train_score=True,
            ).fit(X, y, fit_weights=rows % 4 + 1, sample_weight=sample_weight)
            weighted_refit_score = weighted_search.score(X, y, sample_weight=sample_weight)
        expected = {
            "validate_test": validation["test_score"],
            "validate_train": validation["train_score"],
            "validate_weighted_test": weighted_validation["test_score"],
            "validate_weighted_train": weighted_validation["train_score"],
            "weighted_cv": weighted,
            "named_weighted_cv": weighted,
            "named_splitter_cv": unweighted,
            "search_fold": np.column_stack(
                [search.cv_results_[f"split{fold}_test_score"] for fold in range(len(cv))]
            ).ravel(),
            "best_index": [search.best_index_],
            "best_score": [search.best_score_],
            "refit_score": [search.score(X, y)],
        }
        for prefix, fitted, score, names in (
            ("grid_string", scalar_search, scalar_search.score(X, y), ["score"]),
            ("grid_list", weighted_search, weighted_refit_score, search_names),
            ("random_string", random_single, random_single.score(X, y), ["score"]),
            ("random_list", random_multi, random_multi.score(X, y), search_names),
        ):
            expected.update(search_values(prefix, fitted, score, names, len(cv)))
        for name in metrics:
            for partition in ("test", "train"):
                expected[f"multi_{partition}_{name}"] = multi[f"{partition}_{name}"]
                expected[f"multi_weighted_{partition}_{name}"] = weighted_multi[f"{partition}_{name}"]
    actual = {}
    for line in output(sys.argv[2]):
        key, value = line.split()
        actual.setdefault(key, []).append(float(value))
    assert actual.keys() == expected.keys()
    for key, values in expected.items():
        if key == "best_index" or key.endswith(("_best", "_rank", "_C")):
            np.testing.assert_array_equal(actual[key], values, err_msg=key)
        else:
            np.testing.assert_allclose(actual[key], values, rtol=0, atol=1e-13, err_msg=key)
    count = sum(len(values) for values in expected.values())
    print(f"PASS {count} Pipeline CV and search values against pinned scorer and splitter semantics at {REVISION}")


if __name__ == "__main__":
    main()
