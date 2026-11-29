"""Compare feature-importance selection on dense trees and forests."""
from collections import defaultdict
import subprocess

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.feature_selection import RFE, RFECV, SelectFromModel
from sklearn.tree import (
    DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor,
)

from parity import ROOT, check_reference


def check_near_ties(cases):
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    y = X[:, 0].astype(np.float64) + (1 + 2**-27) * X[:, 1].astype(np.float64)
    regressors = (DecisionTreeRegressor, ExtraTreeRegressor, RandomForestRegressor, ExtraTreesRegressor)
    checks = 0
    for key, kind in enumerate((*regressors, *regressors[2:]), 16):
        params = {"n_estimators": 5, "bootstrap": False} if key >= 18 else {}
        threshold = SelectFromModel(kind(random_state=0, max_features=2, **params), threshold=0.5).fit(X, y)
        scores = threshold.estimator_.feature_importances_
        assert scores[0] < 0.5 < scores[1]
        np.testing.assert_array_equal(scores.astype(np.float32), [0.5, 0.5])
        top = SelectFromModel(threshold.estimator_, prefit=True, threshold=-np.inf, max_features=1)
        rfe = RFE(kind(random_state=0, max_features=2, **params),
                  importance_getter="feature_importances_").fit(X[:, ::-1], y)
        np.testing.assert_array_equal(rfe.support_, [True, False])
        expected = {
            "THRESHOLD_MASK": threshold.get_support()[None, :],
            "TOP_MASK": top.get_support()[None, :],
            "TOP_DATA": top.transform(X),
            "RFE_MASK": rfe.support_[None, :],
            "RFE_RANK": rfe.ranking_[None, :],
        }
        for tag, values in expected.items():
            np.testing.assert_array_equal(cases[key][tag], values, err_msg=f"case {key} {kind.__name__} near-tie {tag}")
            checks += np.size(values)

    cutoff = 0.66666667
    classifier = SelectFromModel(
        DecisionTreeClassifier(random_state=0, max_features=2), threshold=cutoff,
    ).fit(X, [0, 0, 0, 1])
    strongest = classifier.estimator_.feature_importances_.max()
    assert strongest < cutoff < float(np.float32(strongest))
    np.testing.assert_array_equal(cases[22]["THRESHOLD_MASK"], classifier.get_support()[None, :])
    np.testing.assert_array_equal(cases[22]["SHAPE"], [classifier.transform(X).shape])
    checks += 4
    return checks


def check_rfecv_near_tie(case):
    X = np.tile(np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32), (3, 1))
    y = (1 + 2.0**-27) * X[:, 0].astype(np.float64) + X[:, 1].astype(np.float64)
    model = RandomForestRegressor(n_estimators=5, bootstrap=False, max_features=2, random_state=0)
    selector = RFECV(model, cv=3).fit(X, y)
    expected = {
        "RFECV_MASK": [selector.cv_results_[f"split{fold}_support"][0] for fold in range(3)],
        "RFECV_RANK": [selector.cv_results_[f"split{fold}_ranking"][0] for fold in range(3)],
    }
    np.testing.assert_array_equal(expected["RFECV_MASK"], [[True, False]] * 3)
    for tag, values in expected.items():
        np.testing.assert_array_equal(case[tag], values, err_msg=tag)
    return sum(np.size(values) for values in expected.values())


def check_float64_categories(case):
    X = np.zeros((4, 4))[::-1, ::2]
    X[:, 0] = 1 + (np.arange(4) % 2) * 2.0**-30
    assert np.unique(X[:, 0].astype(np.float32)).size == 1
    y = np.array([7, 8, 7, 8], dtype=np.int64)
    weights = np.arange(1, 5, dtype=np.float64)
    selector = SelectFromModel(
        DecisionTreeClassifier(random_state=0, categorical_features=[0]), threshold=0.5,
    ).fit(X, y, sample_weight=weights)
    fitted = selector.estimator_
    selected = selector.transform(X)
    query = X.copy()
    query[2, 0] = 1 + 2.0**-29
    query[3, 0] = np.nan
    with np.errstate(divide="ignore"):
        expected = {
            "MASK": [selector.get_support()],
            "SHAPE": [selected.shape],
            "SCORE": [[fitted.score(X, y, sample_weight=weights)]],
            "PREDICT": np.column_stack((selected[:, 0], fitted.predict(query))),
            "PROBA": fitted.predict_proba(query),
            "LOG_PROBA": fitted.predict_log_proba(query),
        }
    for tag, values in expected.items():
        np.testing.assert_array_equal(case[tag], values, err_msg=f"Float64 categories {tag}")
    return sum(np.size(values) for values in expected.values())


def main():
    check_reference()
    output = subprocess.check_output(
        [ROOT / "builds/tree/feature_importance_selection_driver"], text=True
    )
    cases = defaultdict(lambda: defaultdict(list))
    for line in output.splitlines():
        tag, key, *values = line.split()
        cases[int(key)][tag].append([float(value) for value in values])
    assert set(cases) == set(range(8)) | {9, 10, 12, 14} | set(range(16, 25))

    kinds = (DecisionTreeRegressor, ExtraTreeRegressor, DecisionTreeClassifier, ExtraTreeClassifier)
    forests = (RandomForestRegressor, ExtraTreesRegressor, RandomForestClassifier, ExtraTreesClassifier)
    rows = np.arange(8)
    exact = check_near_ties(cases) + check_float64_categories(cases[23]) + check_rfecv_near_tie(cases[24])
    numeric = 0
    for key, case in sorted(cases.items()):
        if key >= 16:
            continue
        dtype = np.float64 if key % 2 else np.float32
        X = np.zeros((8, 4), dtype=dtype)[::-1, :3]
        X[:, 0] = rows // 4
        X[:, 1] = np.where(rows % 4 == 3, np.nan, rows % 4)
        y = (2 * (rows // 4) + rows % 4 // 2).astype(np.float64)
        weights = np.zeros(16, dtype=dtype)[1::2]
        weights[:] = rows % 3 + 1
        if key < 8:
            model = kinds[key // 2](random_state=0, max_features=3, max_depth=3)
        else:
            model = forests[(key - 8) // 2](
                n_estimators=5, bootstrap=False, random_state=0, max_features=3, max_depth=3,
            )
        selector = SelectFromModel(model, max_features=2).fit(X, y, sample_weight=weights)
        prefit = SelectFromModel(selector.estimator_, max_features=2, prefit=True)
        selected = selector.transform(X)
        assert selected.dtype == dtype

        expected = {
            "MASK": selector.get_support()[None, :],
            "SHAPE": [selected.shape],
            "DATA": np.column_stack((selected.ravel(), prefit.transform(X).ravel())),
        }
        for tag, values in expected.items():
            np.testing.assert_array_equal(case[tag], values, err_msg=f"case {key} {tag}")
            exact += np.size(values)
        np.testing.assert_allclose(case["IMPORTANCE"], [selector.estimator_.feature_importances_],
                                   atol=2e-12, rtol=2e-12, err_msg=f"case {key} importances")
        np.testing.assert_allclose(case["THRESHOLD"], [[selector.threshold_]],
                                   atol=2e-12, rtol=2e-12, err_msg=f"case {key} threshold")
        model.set_params(max_depth=1)
        selector.fit(X, y)
        np.testing.assert_allclose(case["REFIT"], [selector.estimator_.feature_importances_],
                                   atol=2e-12, rtol=2e-12, err_msg=f"case {key} refit")
        numeric += 7
    print(f"PASS dense tree and forest importance selection: {exact} exact, {numeric} numeric comparisons")


if __name__ == "__main__":
    main()
