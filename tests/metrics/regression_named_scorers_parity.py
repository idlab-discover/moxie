"""Compare the public dense regression scorer names against pinned sklearn."""
import argparse
from pathlib import Path

import numpy as np
from sklearn import config_context
from sklearn.dummy import DummyRegressor
from sklearn.metrics import get_scorer
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, cross_validate

from parity import REVISION, native_output, verify_oracle


NAMES = (
    "r2", "explained_variance", "neg_mean_absolute_error",
    "neg_mean_squared_error", "neg_root_mean_squared_error", "neg_median_absolute_error",
)


def expected_scores(dtype):
    row = np.arange(12)
    X = row.astype(dtype).reshape(-1, 1)
    single = ((row * row + row) % 13).astype(dtype)
    y = np.column_stack((single, 2 * (row % 3) - row)).astype(dtype)
    fit_weight = (row % 5 + 1).astype(dtype)
    score_weight = (row % 3 + 1).astype(dtype)
    model = DummyRegressor().fit(X, y, sample_weight=fit_weight)
    scorers = {name: get_scorer(name) for name in NAMES}
    direct = {
        f"direct_{name}": [scorer(model, X, y, sample_weight=score_weight)]
        for name, scorer in scorers.items()
    }
    with config_context(enable_metadata_routing=True):
        estimator = DummyRegressor().set_fit_request(sample_weight="fit_weight")
        for scorer in scorers.values():
            scorer.set_score_request(sample_weight="score_weight")
        cv = cross_validate(
            estimator, X, y, scoring=scorers, cv=KFold(3), error_score="raise",
            params={"fit_weight": fit_weight, "score_weight": score_weight},
        )
        max_cv = cross_val_score(
            estimator, X, single, scoring="neg_max_error", cv=KFold(3),
            error_score="raise", params={"fit_weight": fit_weight},
        )
        if dtype is np.float64:
            scorer = get_scorer("neg_mean_squared_error").set_score_request(
                sample_weight="score_weight"
            )
            search = GridSearchCV(
                DummyRegressor(strategy="constant").set_fit_request(sample_weight="fit_weight"),
                {"constant": [1.0, 6.0]}, scoring=scorer, cv=KFold(3), error_score="raise",
            ).fit(X, single, fit_weight=fit_weight, score_weight=score_weight)
            direct["search_mean"] = search.cv_results_["mean_test_score"]
            direct["search_best"] = [search.best_index_]
            direct["search_refit"] = [search.score(X, single, score_weight=score_weight)]
    max_model = DummyRegressor().fit(X, single, sample_weight=fit_weight)
    direct["direct_neg_max_error"] = [get_scorer("neg_max_error")(max_model, X, single)]
    return direct | {f"cv_{name}": cv[f"test_{name}"] for name in NAMES} | {
        "cv_neg_max_error": max_cv,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    verify_oracle(regression=True)
    actual = native_output(args.executable, expected_warnings=[])
    expected = {
        f"{dtype.__name__}_{key}": values
        for dtype in (np.float32, np.float64)
        for key, values in expected_scores(dtype).items()
    }
    np.testing.assert_equal(set(actual), set(expected))
    for name, values in expected.items():
        # Float32 fits and the oracle's Float32 metric arithmetic can round
        # differently from Moxie's Float64 metric reductions.
        tolerance = 2e-6 if name.startswith("float32_") else 1e-14
        np.testing.assert_allclose(actual[name], values, atol=tolerance, rtol=tolerance, err_msg=name)
    print(f"Matched 14 direct scores, 42 CV scores and 4 grid search values against sklearn {REVISION}.")


if __name__ == "__main__":
    main()
