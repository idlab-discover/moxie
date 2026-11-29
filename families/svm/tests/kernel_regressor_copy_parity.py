"""Compare fitted SVR and NuSVR copies with the pinned sklearn reference."""

from copy import deepcopy
from pathlib import Path
import subprocess

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.feature_selection import SelectFromModel, _from_model
from sklearn.svm import NuSVR, SVR, _base, _classes

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parents[2] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def linear_kernel(query, train):
    return query @ train.T


def main():
    assert subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True
    ).strip() == REVISION
    for module in (_base, _classes, _from_model):
        path = Path(*module.__name__.split(".")).with_suffix(".py")
        expected = subprocess.check_output(
            ["git", "-C", REFERENCE, "show", f"{REVISION}:{path}"]
        )
        assert Path(module.__file__).read_bytes() == expected, module.__file__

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
    print("PASS pinned sklearn fitted SVR/NuSVR copies and prefit SVR selection")


if __name__ == "__main__":
    main()
