"""Float64 tree input contracts against the pinned source-built sklearn."""
from collections import defaultdict
import subprocess
import warnings

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.tree import (
    DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor,
)

from parity import ROOT, check_reference


def main():
    check_reference()
    output = subprocess.check_output([ROOT / "builds/tree/float64_driver"], text=True)
    cases = defaultdict(lambda: defaultdict(list))
    for line in output.splitlines():
        tag, key, *values = line.split()
        cases[int(key)][tag].append([float(value) for value in values])
    assert set(cases) == set(range(24))
    comparisons = 0

    def compare(tag, expected, *, exact=False):
        nonlocal comparisons
        actual = cases[key][tag]
        if exact:
            np.testing.assert_array_equal(actual, expected, err_msg=f"case {key}, {tag}")
        else:
            # Permit Float64 accumulation and logarithm roundoff in tree statistics.
            np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12,
                                       err_msg=f"case {key}, {tag}")
        comparisons += np.size(expected)

    rows = np.arange(8)
    step = 2.0 ** -30
    estimators = (
        DecisionTreeRegressor, ExtraTreeRegressor, DecisionTreeClassifier, ExtraTreeClassifier,
    )
    for key in sorted(cases):
        categorical = key >= 12
        estimator = estimators[key % 12 // 3]
        classifier = estimator in (DecisionTreeClassifier, ExtraTreeClassifier)
        first = (1 if categorical else rows // 4) + (rows % 2) * step
        second = np.where(rows % 4 == 3, np.nan, rows % 4)
        X = np.column_stack((first, second))
        layout = key % 3
        if layout == 1:
            X = np.asfortranarray(X)
        elif layout == 2:
            backing = np.zeros((8, 4))
            view = backing[::-1, ::2]
            view[:] = X
            X = view
        high = rows % 2 == 1 if categorical else rows >= 4
        y = np.where(high, 8, 3) if classifier else np.where(high, 5.25, 0.5)
        weights = 1 + rows % 3
        model = estimator(
            random_state=0, max_features=2, max_depth=2,
            categorical_features=[0] if categorical else None,
        )
        with np.testing.assert_raises(NotFittedError):
            model.predict(X)
        with np.testing.assert_raises(NotFittedError):
            _ = model.feature_importances_
        model.fit(X, y, sample_weight=weights)
        query = X.copy()
        query[0, 0] = 1 + 2 * step if categorical else 0.5 + step
        query[0, 1] = np.nan

        compare("FIT", [[model.tree_.node_count, model.score(X, y, sample_weight=weights)]],
                exact=True)
        compare("PRED", np.column_stack((model.apply(query), model.predict(query))), exact=True)
        assert model.feature_importances_.dtype == np.float64
        compare("IMPORTANCE", model.feature_importances_[None, :])
        path = model.cost_complexity_pruning_path(X, y, sample_weight=weights)
        compare("PATH", np.column_stack((path.ccp_alphas, path.impurities)))
        if classifier:
            compare("PROBA", model.predict_proba(query), exact=True)
            with np.errstate(divide="ignore"):
                compare("LOG", model.predict_log_proba(query))

        overflow = X.copy()
        overflow[0, 1] = 1e40
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "overflow encountered in cast", RuntimeWarning)
            with np.testing.assert_raises(ValueError):
                model.predict(overflow)
            with np.testing.assert_raises(ValueError):
                model.fit(overflow, y)
        with np.testing.assert_raises(ValueError):
            estimator().fit(np.empty((0, 2)), y)
        with np.testing.assert_raises(ValueError):
            model.apply(np.zeros((8, 1)))
        model.fit(X, np.full(8, 2))
        assert model.get_n_leaves() == 1
        np.testing.assert_array_equal(model.predict(X), 2)
        compare("REFIT_IMPORTANCE", model.feature_importances_[None, :], exact=True)

    print(f"PASS Float64 tree features: {comparisons} comparisons across {len(cases)} fits")


if __name__ == "__main__":
    main()
