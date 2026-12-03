"""Compare fitted SVR and NuSVR copies with the scikit-learn 1.9.1 wheel."""

from copy import deepcopy
from pathlib import Path
import subprocess

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.feature_selection import SelectFromModel
from sklearn.svm import NuSVR, SVR

ROOT = Path(__file__).resolve().parent


def linear_kernel(query, train):
    return query @ train.T


def main():
    output = subprocess.check_output(
        [ROOT / "builds/test_kernel_regressor_copy"], text=True
    )
    actual = {}
    for line in output.splitlines():
        name, quantity, value = line.split()
        actual.setdefault((name, quantity), []).append(float(value))

    rows = np.arange(8)
    X = np.column_stack((rows - 3.5, rows % 2))
    y = 2.0 * X[:, 0] - 0.5 * X[:, 1] + (rows % 3) / 8.0
    cases = {
        "SVR": SVR(kernel="linear", C=2.0, tol=1e-9),
        "NuSVR": NuSVR(kernel="linear", C=2.0, tol=1e-9),
        "callable-NuSVR": NuSVR(kernel=linear_kernel, C=2.0, tol=1e-9),
    }

    expected = {}
    for name, model in cases.items():
        model.fit(X, y)
        fitted = deepcopy(model)
        try:
            clone(model).predict(X)
        except NotFittedError:
            pass
        else:
            raise AssertionError(f"{name} clone retained learned state")
        model.fit(X, y + 10.0)
        expected[name, "prediction"] = fitted.predict(X)
        if fitted.kernel == "linear":
            expected[name, "coefficient"] = fitted.coef_.ravel()
        if name == "SVR":
            selector = SelectFromModel(fitted, prefit=True).fit(X)
            np.testing.assert_array_equal(
                actual.pop((name, "selected")), selector.transform(X).ravel()
            )

    assert actual.keys() == expected.keys()
    for key, reference in expected.items():
        np.testing.assert_allclose(
            actual[key], reference, rtol=2e-7, atol=2e-8, err_msg=str(key)
        )
    print("PASS sklearn 1.9.1 fitted SVR/NuSVR copies and prefit SVR selection")


if __name__ == "__main__":
    main()
