"""Compare generic feature-importance selection on dense trees and forests."""
from collections import defaultdict
import subprocess

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.feature_selection import SelectFromModel
from sklearn.tree import (
    DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor,
)

from parity import ROOT, check_reference


def main():
    check_reference()
    output = subprocess.check_output(
        [ROOT / "builds/tree/feature_importance_selection_driver"], text=True
    )
    cases = defaultdict(lambda: defaultdict(list))
    for line in output.splitlines():
        tag, key, *values = line.split()
        cases[int(key)][tag].append([float(value) for value in values])
    assert set(cases) == set(range(8)) | {9, 10, 12, 14}

    kinds = (DecisionTreeRegressor, ExtraTreeRegressor, DecisionTreeClassifier, ExtraTreeClassifier)
    forests = (RandomForestRegressor, ExtraTreesRegressor, RandomForestClassifier, ExtraTreesClassifier)
    rows = np.arange(8)
    exact = numeric = 0
    for key, case in sorted(cases.items()):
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
        tol = 2e-7 if dtype == np.float32 else 2e-12
        np.testing.assert_allclose(case["THRESHOLD"], [[selector.threshold_]],
                                   atol=tol, rtol=tol, err_msg=f"case {key} threshold")
        model.set_params(max_depth=1)
        selector.fit(X, y)
        np.testing.assert_allclose(case["REFIT"], [selector.estimator_.feature_importances_],
                                   atol=2e-12, rtol=2e-12, err_msg=f"case {key} refit")
        numeric += 7
    print(f"PASS dense tree and forest importance selection: {exact} exact, {numeric} numeric comparisons")


if __name__ == "__main__":
    main()
